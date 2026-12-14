"""One on-policy four-example diagnostic update on the official LongTutor prompt."""

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoTokenizer, StoppingCriteria

from scripts.experiments.diagnosis_probe import train_official_labels as baseline

GENERATION_LIMIT = 3000


class MissingStudentDiagnosis(ValueError):
    """The student did not generate a usable diagnosis in the expected JSON slots."""


class ThroughDiagnosis(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, ids, scores, **kwargs):
        tail = ids[0, self.prompt_length :]
        if len(tail) % 8:
            return False
        text = self.tokenizer.decode(tail[-32:], clean_up_tokenization_spaces=False)
        return bool(re.search(r'"diagnosis"\s*:\s*"[^"]+"', text))


def valid_memory_prefix(items):
    return (
        isinstance(items, list)
        and 1 <= len(items) <= 3
        and all(
            isinstance(item, dict)
            and item.get("id") == f"Q{i}"
            and isinstance(item.get("answer"), str)
            for i, item in enumerate(items, 1)
        )
    )


def unfinished_memory_answer(memory_text):
    # Probe the parser only. Never pass repaired text to the teacher or student.
    # At the cutoff an escape may be missing its letter or up to four hex digits.
    marker = "__cutoff__"
    for escape_tail in ("", "n", "0", "00", "000", "0000"):
        try:
            items = json.loads(memory_text + escape_tail + marker + '"}]')
        except json.JSONDecodeError:
            continue
        if valid_memory_prefix(items) and items[-1]["answer"].endswith(marker):
            # Verify which field was open even if another field already contained the marker.
            other = json.loads(memory_text + escape_tail + marker + 'X"}]')
            return other[-1]["answer"] == items[-1]["answer"] + "X"
    return False


def diagnosis_span(tokenizer, response, *, generation_limit=None):
    def decode(ids):
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False)

    raw = decode(response)
    # Accept the JSON emitted with an optional markdown fence.
    start = raw.find("{")
    field = re.match(r'\{\s*"memory"\s*:\s*', raw[start:])
    if not field:
        raise MissingStudentDiagnosis(
            "Student response did not start with official memory field"
        )
    offset = start + field.end()
    try:
        memory, end = json.JSONDecoder().raw_decode(raw[offset:])
    except json.JSONDecodeError as exc:
        if len(response) == generation_limit and unfinished_memory_answer(raw[offset:]):
            return None
        raise MissingStudentDiagnosis("Invalid student memory JSON") from exc
    if not valid_memory_prefix(memory) or len(memory) != 3:
        raise MissingStudentDiagnosis("Invalid student memory slots")
    offset += end
    field = re.match(r'\s*,\s*"diagnosis"\s*:\s*"([^"]+)"', raw[offset:])
    if not field or field[1] not in baseline.archive.LABELS:
        raise MissingStudentDiagnosis("Invalid diagnosis after student memory")

    def boundary(char_offset):
        lo, hi = 0, len(response)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(decode(response[:mid])) < char_offset:
                lo = mid + 1
            else:
                hi = mid
        if decode(response[:lo]) != raw[:char_offset]:
            raise ValueError("Diagnosis crosses token boundary")
        return lo

    first, last = (boundary(offset + i) for i in field.span(1))
    return first, last


def privileged(tokenizer, public, label):
    decoded = tokenizer.decode(public, clean_up_tokenization_spaces=False)
    head, sep, tail = decoded.rpartition("<|im_end|>")
    if not sep or tail != "\n<|im_start|>assistant\n":
        raise ValueError("Unexpected official chat boundary")
    if tokenizer.encode(decoded, add_special_tokens=False) != public:
        raise ValueError("Public prompt failed round trip")
    return tokenizer.encode(
        head + "\n训练参考诊断：" + label + sep + tail, add_special_tokens=False
    )


def decision_logits(model, prompt, response, first, last):
    # The final input position predicts the final diagnosis token.
    x = torch.tensor([prompt + response[: last - 1]], device="cuda")
    return (
        model(input_ids=x, logits_to_keep=last - first, use_cache=False)
        .logits[0]
        .float()
    )


def sync_time():
    torch.cuda.synchronize()
    return time.monotonic()


def log_case(out, record):
    line = json.dumps(record)
    with (out / "steps.jsonl").open("a", encoding="utf8") as log:
        print(line, file=log)
    print(line, flush=True)


def run(args):
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.action_distillation.provenance import verified_base

    out = args.out
    out.mkdir(exist_ok=False)
    info = verified_base(args.bundle, args.model)
    baseline.check_base_directory(args.model)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    formal = getattr(args, "formal", False)
    records = load_records(args.bundle, formal)
    evidence_protocol = None
    if getattr(args, "evidence_targets", None):
        from scripts.experiments.diagnosis_probe import online_evidence

        evidence_protocol = online_evidence.attach(records, args.evidence_targets)
        (out / "evidence_protocol.json").write_text(json.dumps(evidence_protocol), encoding="utf8")
    model = baseline.new_student(args.model)
    reduce_mlp_peak(model, training_only=True)
    # The math fallback materializes a quadratic attention tensor for 28k histories.
    torch.backends.cuda.enable_math_sdp(False)
    if any(x["frobenius"] for x in baseline.update_norms(model).values()):
        raise ValueError("Nonzero initial adapter")
    params = [p for p in model.parameters() if p.requires_grad]
    versions = {
        n: p._version for n, p in model.named_parameters() if not p.requires_grad
    }
    opt = torch.optim.AdamW(params, lr=baseline.LR, weight_decay=0)
    if not formal:
        train_batch(model, opt, params, versions, tok, records, out, args, info)
        return

    completed = []
    start = 0
    resume = getattr(args, "resume", None)
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if (
            state["order"] != [r["id"] for r in records]
            or state["base"] != info["base_revision"]
            or state.get("evidence_protocol") != evidence_protocol
        ):
            raise ValueError("Checkpoint sample order or base mismatch")
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        completed = state["completed"]
        start = len(completed) * baseline.ACCUM
        if not 0 < start < len(records):
            raise ValueError("Resume requires a partially completed training run")
        del state
    order = [r["id"] for r in records]
    (out / "order.json").write_text(json.dumps(order), encoding="utf8")
    for offset in range(start, len(records), baseline.ACCUM):
        batch = records[offset : offset + baseline.ACCUM]
        dest = out / f"batch_{offset // baseline.ACCUM + 1:03d}"
        dest.mkdir()
        result = train_batch(
            model,
            opt,
            params,
            versions,
            tok,
            batch,
            dest,
            args,
            info,
            save_adapter=offset in (0, len(records) - baseline.ACCUM),
            allow_empty=offset > 0,
        )
        completed.append(result)
        state = dict(
            order=order,
            base=info["base_revision"],
            evidence_protocol=evidence_protocol,
            completed=completed,
            adapter=get_peft_model_state_dict(model),
            optimizer=opt.state_dict(),
            cpu_rng=torch.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state(),
        )
        torch.save(state, out / "checkpoint.tmp")
        (out / "checkpoint.tmp").replace(out / "checkpoint.pt")
        del state
    receipt = dict(
        rows=len(records),
        steps=sum(r["steps"] for r in completed),
        supervised_rows=sum(r["supervised_rows"] for r in completed),
        batches=len(completed),
        final_adapter=f"batch_{len(completed):03d}/adapter",
    )
    if evidence_protocol is not None:
        receipt["evidence_protocol"] = evidence_protocol
        receipt["evidence_rows"] = sum(r["evidence_rows"] for r in completed)
        adapter = out / receipt["final_adapter"]
        receipt["adapter_files"] = {
            n: baseline.archive.digest(adapter / n) for n in ("adapter_model.safetensors", "adapter_config.json")
        }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")


def load_records(bundle, formal):
    if formal:
        rows = baseline.load_inputs(bundle)
        if len(rows) != 420:
            raise ValueError("Expected all 420 frozen training examples")
        random.Random(baseline.SEED).shuffle(rows)
        return [
            {
                "id": r["sample_id"],
                "gold": r["gold"],
                "prompt_ids": r["input_ids"][: r["prompt_tokens"]],
            }
            for r in rows
        ]
    records = [
        json.loads(line) for line in (bundle / "panel.jsonl").read_bytes().splitlines()
    ]
    if (
        len(records) != 4
        or len({r["id"] for r in records}) != 4
        or {r["gold"] for r in records} != set(baseline.archive.LABELS)
    ):
        raise ValueError("Expected one frozen training example per class")
    return records


def train_batch(
    model,
    opt,
    params,
    versions,
    tok,
    records,
    out,
    args,
    info,
    *,
    save_adapter=True,
    allow_empty=False,
):
    from scripts.experiments.action_distillation.v3 import action_kl

    torch.cuda.reset_peak_memory_stats()
    start = sync_time()
    anchor = None
    missing = []
    evidence_rows = 0
    evidence_probe = None
    for i, row in enumerate(records):
        public = row["prompt_ids"]
        teacher = privileged(tok, public, row["gold"])
        if max(len(public), len(teacher)) + GENERATION_LIMIT > 32768:
            raise ValueError("Official generation would overflow context")
        model.eval()
        t0 = sync_time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.tensor([public], device="cuda")
            generated = model.generate(
                x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=GENERATION_LIMIT,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.eos_token_id,
                stopping_criteria=[ThroughDiagnosis(tok, len(public))],
            )
            response = generated[0, len(public) :].tolist()
            del x, generated
        t1 = sync_time()
        (out / f"response_{i}.json").write_text(
            json.dumps(
                {
                    "id": row["id"],
                    "response_ids": response,
                    "text": tok.decode(response, clean_up_tokenization_spaces=False),
                },
                ensure_ascii=False,
            ),
            encoding="utf8",
        )
        reason = "budget_exhausted_in_memory_answer"
        try:
            span = diagnosis_span(tok, response, generation_limit=GENERATION_LIMIT)
        except MissingStudentDiagnosis as exc:
            if not getattr(args, "formal", False) and "evidence" not in row:
                raise
            reason, span = str(exc), None
        record = {
            "id": row["id"],
            "public_tokens": len(public),
            "teacher_tokens": len(teacher),
            "generated_tokens": len(response),
            "rollout_s": t1 - t0,
        }
        if span is None:
            missing.append(row["id"])
            log_case(
                out,
                dict(
                    record,
                    status=reason,
                    label_tokens=[],
                    kl=None,
                ),
            )
            continue
        first, last = span
        with (
            torch.no_grad(),
            model.disable_adapter(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            target = decision_logits(model, teacher, response, first, last)
        t2 = sync_time()
        if anchor is None:
            anchor = (teacher, response, first, last)
            if save_adapter:
                reference = target.cpu()
        model.train()
        check_probe = ("evidence" in row and row["evidence"]["positive"] and
                       not getattr(args, "formal", False) and evidence_probe is None)
        if check_probe:
            from scripts.experiments.diagnosis_probe import online_evidence

            evidence_probe = {"id": row["id"], **online_evidence.probe_gradient(
                model, public, response, first, last, row["evidence"], decision_logits)}
        with (
            torch.autograd.graph.save_on_cpu(pin_memory=True),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            aux = None
            if "evidence" in row:
                from scripts.experiments.diagnosis_probe import online_evidence

                scores, aux = online_evidence.student_forward(
                    model, public, response, first, last, row["evidence"], decision_logits
                )
            else:
                scores = decision_logits(model, public, response, first, last)
            kl = action_kl(scores, target)
            loss = kl if aux is None else kl + online_evidence.WEIGHT * aux
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training objective")
        if check_probe and aux.detach().item() != evidence_probe["evidence_nll"]:
            raise ValueError("Citation probe and training forward disagree")
        (loss / len(records)).backward()
        t3 = sync_time()
        log_case(
            out,
            dict(
                record,
                status="backward",
                label_tokens=response[first:last],
                start=first,
                end=last,
                kl=float(kl.detach()),
                **({"evidence_nll": float(aux.detach()) if aux is not None else None,
                    "objective": float(loss.detach()), "query_index":len(public) + first - 1}
                   if "evidence" in row else {}),
                teacher_s=t2 - t1,
                student_s=t3 - t2,
            ),
        )
        evidence_rows += int(aux is not None)
        del loss, kl, aux, scores, target
    coverage = {
        "rows": len(records),
        "supervised_rows": len(records) - len(missing),
        "loss_denominator": len(records),
        "missing_diagnosis_ids": missing,
    }
    if "evidence" in records[0]:
        coverage["evidence_rows"] = evidence_rows
        if not getattr(args, "formal", False):
            if evidence_probe is None:
                raise ValueError("Citation smoke requires at least one supervised citation rollout")
            coverage["evidence_gradient_probe"] = evidence_probe
    if anchor is None:
        if any(p._version != versions[n] for n, p in model.named_parameters() if n in versions):
            raise ValueError("Frozen teacher changed")
        receipt = dict(coverage, steps=0, status="no_diagnosis_supervision",
                       teacher_logits_verified=False, teacher_fixed=True)
        (out / "receipt.json").write_text(
            json.dumps(receipt, indent=2), encoding="utf8"
        )
        if allow_empty:
            if save_adapter:
                model.save_pretrained(out / "adapter")
            return receipt
        raise RuntimeError("No student diagnosis positions in the panel; zero updates")
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True))
    if norm <= 0:
        raise ValueError("Missing student gradient")
    opt.step()
    opt.zero_grad(set_to_none=True)
    end = sync_time()
    model.eval()
    if any(p._version != versions[n] for n, p in model.named_parameters() if n in versions):
        raise ValueError("Frozen teacher changed")
    effective = None
    if save_adapter:
        with (
            torch.no_grad(),
            model.disable_adapter(),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            after = decision_logits(model, *anchor).cpu()
        if not torch.equal(reference, after):
            raise ValueError("Frozen teacher output changed")
        effective = math.sqrt(
            sum(v["frobenius"] ** 2 for v in baseline.update_norms(model).values())
        )
        if not 0 < effective < math.inf:
            raise ValueError("No effective LoRA update")
        model.save_pretrained(out / "adapter")
        weights = load_file(str(out / "adapter/adapter_model.safetensors"))
        set_peft_model_state_dict(model, weights)
        actual = get_peft_model_state_dict(model)
        if set(actual) != set(weights) or any(
            not torch.equal(v.cpu(), weights[k]) for k, v in actual.items()
        ):
            raise ValueError("Adapter reload mismatch")
    receipt = {
        **coverage,
        "steps": 1,
        "status": "partial_supervision" if missing else "full_supervision",
        "base": info["base_revision"],
        "gradient_norm": norm,
        "effective_lora_delta": effective,
        "teacher_fixed": True,
        "teacher_logits_verified": save_adapter,
        "reload_verified": save_adapter,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "update_seconds": end - start,
        "gpu": torch.cuda.get_device_name(),
        "model_dir": str(args.model),
        "seed": baseline.SEED,
        "lr": baseline.LR,
        "rollout": "official student greedy through diagnosis",
        "loss": "sum of per-case mean diagnosis KL(T||S) divided by all attempted cases; empty mask contributes zero",
    }
    if "evidence" in records[0]:
        receipt["loss"] += f"; add {online_evidence.WEIGHT} * reference selection NLL on eligible rollouts"
        if save_adapter:
            receipt["adapter_files"] = {
                n: baseline.archive.digest(out / "adapter" / n)
                for n in ("adapter_model.safetensors", "adapter_config.json")
            }
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(receipt, flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "bundle", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--formal", action="store_true", help="Train one epoch on the audited 420 rows"
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="Completed batch checkpoint from the same formal experiment",
    )
    parser.add_argument("--evidence-targets", type=Path, help="Add training-only history citation supervision")
    args = parser.parse_args()
    if args.resume and not args.formal:
        parser.error("--resume requires --formal")
    run(args)
