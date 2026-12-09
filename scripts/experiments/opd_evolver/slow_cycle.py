"""Diagnostic slow loop: fixed privileged teacher, public on-policy evidence and no-retrieval evaluation."""

import argparse
import gc
import math
from functools import wraps
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from scripts.experiments.action_distillation import provenance, v3
from scripts.experiments.diagnosis_probe.run import candidate_tokens

from .slow_cycle_data import (
    EVIDENCE_TOKENS,
    LABELS,
    SEED,
    SUFFIX,
    citation_status,
    digest,
    read,
    rows,
    save,
    tokens,
    write_rows,
)


def label_ids(tok):
    _, paths = candidate_tokens(tok, SUFFIX)
    first = [paths[label][0] for label in LABELS]
    if len(set(first)) != len(LABELS):
        raise ValueError("Diagnosis first tokens must distinguish every label")
    return first


def checked_data(folder):
    cfg = read(folder / "manifest.json")
    for name, sha in cfg["files"].items():
        if digest(folder / name) != sha:
            raise ValueError("Input hash changed: " + name)
    return cfg


def logits(model, ids, choices):
    device = model.get_input_embeddings().weight.device
    x = torch.tensor([ids], device=device)
    if x.size(1) > model.config.max_position_embeddings:
        raise ValueError("Context overflow")
    return (
        model(input_ids=x, use_cache=False, logits_to_keep=1)
        .logits[0, -1, choices]
        .float()
    )


@torch.no_grad()
def evidence_rollout(model, tok, public, sample, seed):
    model.eval()
    torch.manual_seed(seed)
    x = torch.tensor([public], device=model.get_input_embeddings().weight.device)
    gen = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        max_new_tokens=EVIDENCE_TOKENS,
        do_sample=sample,
        **({"temperature": 0.7, "top_p": 0.9} if sample else {}),
        use_cache=True,
        pad_token_id=tok.eos_token_id,
    )
    result = gen[0, x.size(1) :].tolist()
    end = model.generation_config.eos_token_id
    stop = set(end if isinstance(end, list) else [end, tok.eos_token_id])
    cut = next((i for i, v in enumerate(result) if v in stop), len(result))
    return result[:cut]


def attach(model):
    count = model.config.num_hidden_layers
    return get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            layers_to_transform=list(range(max(0, count - 4), count)),
            bias="none",
        ),
    )


def reduce_mlp_peak(model):
    from torch.utils.checkpoint import checkpoint

    def chunked(fn):
        @wraps(fn)
        def forward(h):
            if h.size(1) <= 2048:
                return fn(h)

            def block(x):
                if torch.is_grad_enabled() and x.requires_grad:
                    return checkpoint(fn, x, use_reentrant=False)
                return fn(x)

            return torch.cat([block(x) for x in h.split(2048, dim=1)], dim=1)

        return forward

    for layer in model.get_base_model().model.layers:
        layer.mlp.forward = chunked(layer.mlp.forward)


def metrics(data, pred):
    if not data or len(data) != len(pred):
        raise ValueError("Incomplete denominator")
    mat = [[0] * 5 for _ in LABELS]
    for r, p in zip(data, pred, strict=True):
        mat[LABELS.index(r["gold"])][LABELS.index(p) if p in LABELS else 4] += 1
    support = [sum(row) for row in mat]
    f1 = [
        2 * row[i] / max(1, support[i] + sum(r[i] for r in mat))
        for i, row in enumerate(mat)
    ]
    return {
        "total": len(data),
        "correct": sum(row[i] for i, row in enumerate(mat)),
        "support": support,
        "recall": [
            row[i] / n if n else None
            for i, (row, n) in enumerate(zip(mat, support, strict=True))
        ],
        "macro_f1": sum(f1) / 4,
        "matrix": mat,
        "label_order": LABELS,
    }


def admission(data, records):
    if [r["id"] for r in records] != [r["id"] for r in data]:
        raise ValueError("Unpaired gate")
    stats = {}
    for arm in ("blind", "blind_rule", "gold", "gold_rule"):
        scores = torch.tensor([r[arm] for r in records], dtype=torch.float64)
        if not torch.isfinite(scores).all() or scores.shape != (len(data), 4):
            raise ValueError("Invalid teacher scores")
        pred = [LABELS[i] for i in scores.argmax(-1).tolist()]
        stats[arm] = metrics(data, pred)
        stats[arm]["gold_nll"] = float(
            torch.nn.functional.cross_entropy(
                scores, torch.tensor([LABELS.index(r["gold"]) for r in data])
            )
        )
    a, b = stats["blind"], stats["blind_rule"]
    passed = (
        b["macro_f1"] > a["macro_f1"]
        and b["correct"] >= a["correct"]
        and b["recall"][0] > a["recall"][0]
        and b["recall"][2] >= a["recall"][2]
        and stats["gold_rule"]["gold_nll"] < stats["gold"]["gold_nll"]
    )
    return {"passed": passed, "arms": stats}


def append(path, row):
    import json

    with path.open("a", encoding="utf8") as f:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f, flush=True)


def train_arm(
    model,
    tok,
    data,
    rule,
    arm,
    out,
    choices,
    initial,
    *,
    encode=None,
    hard_labels=False,
):
    if encode is None:
        encode = tokens
    out.mkdir()
    named = {n: v for n, v in model.named_parameters() if v.requires_grad}
    if not named or any("lora_" not in n for n in named):
        raise ValueError("Unexpected trainables")
    if set(named) != set(initial):
        raise ValueError("Trainable set changed")
    with torch.no_grad():
        for n, p in named.items():
            p.copy_(initial[n])
    start = v3.fresh_lora_hash(model)
    frozen = {n: p._version for n, p in model.named_parameters() if n not in named}
    opt = torch.optim.AdamW(named.values(), lr=1e-5, weight_decay=0)
    trailer = tok.encode(SUFFIX, add_special_tokens=False)
    before = None
    steps = 0
    for i, row in enumerate(data):
        public = encode(tok, row, "public", rule)
        teacher = public if hard_labels else encode(tok, row, arm, rule)
        rollout = evidence_rollout(model, tok, public, True, SEED + i)
        suffix = rollout + trailer
        target = None
        if (
            not hard_labels or i == 0
        ):  # CE uses the first forward only as a frozen-weight probe.
            with v3.base_teacher_forward(model):
                target = logits(model, teacher + suffix, choices)
                if i == 0:
                    before = target.detach().cpu()
        model.train()
        scores = logits(model, public + suffix, choices)
        if hard_labels:
            label = torch.tensor(LABELS.index(row["gold"]), device=scores.device)
            loss = torch.nn.functional.cross_entropy(scores, label)
        else:
            loss = v3.action_kl(scores, target)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite diagnosis loss")
        window = min(2, len(data) - (i // 2) * 2)
        (loss / window).backward()
        grad = None
        if (i + 1) % 2 == 0 or i + 1 == len(data):
            grad = float(
                torch.nn.utils.clip_grad_norm_(
                    named.values(), 1, error_if_nonfinite=True
                )
            )
            if grad <= 0:
                raise ValueError("No diagnostic gradient")
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
        if i == 0:
            anchor = teacher + suffix
        append(
            out / "steps.jsonl",
            {
                "id": row["id"],
                "gold": row["gold"],
                "rollout": rollout,
                "seed": SEED + i,
                "evidence": tok.decode(rollout),
                "citation_status": citation_status(row["problem"], tok.decode(rollout)),
                "teacher": None if hard_labels else target.detach().tolist(),
                "student": scores.detach().tolist(),
                "student_prompt_tokens": len(public),
                "teacher_prompt_tokens": len(teacher),
                ("ce" if hard_labels else "kl"): loss.item(),
                "grad_norm": grad,
                "step": steps,
                "diagnosis_positions": 1,
            },
        )
    model.eval()
    with v3.base_teacher_forward(model):
        after = logits(model, anchor, choices).cpu()
    delta = math.sqrt(
        sum(
            (p.detach().float().cpu() - initial[n].float()).square().sum().item()
            for n, p in named.items()
        )
    )
    fixed = all(
        p._version == frozen[n] for n, p in model.named_parameters() if n in frozen
    )
    final = v3.fresh_lora_hash(model)
    if (
        not fixed
        or not torch.equal(before, after)
        or not math.isfinite(delta)
        or delta <= 0
        or start == final
        or steps != (len(data) + 1) // 2
    ):
        raise ValueError("Student update/frozen teacher audit failed")
    model.save_pretrained(out / "adapter")
    receipt = {
        "initial": start,
        "final": final,
        "delta_l2": delta,
        "steps": steps,
        "cases": len(data),
        "teacher_fixed": fixed,
        "teacher_check": before.tolist(),
        "lr": 1e-5,
        "loss": (
            "gold CE over four diagnosis actions"
            if hard_labels
            else "teacher-to-student KL at first distinct English diagnosis token"
        ),
        "trainable": list(named),
        "effective_decisions": len(data),
        "adapter_sha256": digest(out / "adapter/adapter_model.safetensors"),
        "adapter_config_sha256": digest(out / "adapter/adapter_config.json"),
    }
    save(out / "receipt.json", receipt)
    return receipt


@torch.no_grad()
def evaluate(model, tok, data, rule, choices, out):
    model.eval()
    pred = []
    for r in data:
        public = tokens(tok, r, "public", rule)
        ev = evidence_rollout(model, tok, public, False, SEED)
        scores = logits(
            model, public + ev + tok.encode(SUFFIX, add_special_tokens=False), choices
        )
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid held-out scores")
        answer = LABELS[scores.argmax().item()]
        append(
            out / "diagnosis.jsonl",
            {
                "id": r["id"],
                "gold": r["gold"],
                "prefix_ids": ev,
                "citation_status": citation_status(r["problem"], tok.decode(ev)),
                "scores": scores.tolist(),
                "prediction": answer,
            },
        )
        pred.append(answer)
    save(out / "diagnosis_summary.json", metrics(data, pred))


def official_smoke(
    folder, out, model_dir, model, tok, dev, lengths, *, require_parse=True
):
    from . import eval_smoke

    # Two actual development cases, fixed without consulting their generated answers.
    subset = sorted(dev, key=lambda r: lengths[r["id"]]["public"], reverse=True)[:2]
    keys = {r["id"] for r in subset}
    bundle = out / "smoke_official_input"
    bundle.mkdir()
    import shutil

    shutil.copytree(folder / "official/upstream", bundle / "upstream")
    for name in ("inputs.jsonl", "queries.jsonl"):
        selected = [r for r in rows(folder / "official" / name) if r["_key"] in keys]
        if len(selected) != len(keys):
            raise ValueError("Incomplete official smoke inputs")
        write_rows(bundle / name, selected)
    reference_hashes = read(folder / "official/prompt_hashes.json")
    save(bundle / "prompt_hashes.json", {k: reference_hashes[k] for k in keys})
    dest = out / "smoke_official"
    eval_smoke.main(
        ["--bundle", str(bundle), "--model", str(model_dir), "--out", str(dest)],
        loaded_model=model,
        loaded_tokenizer=tok,
    )
    answers = {r["_key"]: r.get("diagnosis") for r in rows(dest / "predictions.jsonl")}
    guesses = [answers[r["id"]] for r in subset]
    result = metrics(subset, guesses)
    save(dest / "summary.json", result)
    if require_parse and not any(g in LABELS for g in guesses):
        raise ValueError(
            "Official smoke produced no parseable diagnosis; failure rows preserved"
        )
    return result


def run(folder, model_dir, out):
    out.mkdir(parents=True, exist_ok=False)
    cfg = checked_data(folder)
    provenance.verified_base(folder, model_dir)
    from importlib.metadata import version

    save(
        out / "environment.json",
        {p: version(p) for p in ("torch", "transformers", "peft", "accelerate")},
    )
    rule = cfg["rule"]
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    choices = label_ids(tok)
    set_seed(SEED)
    bare = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model = attach(bare)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    reduce_mlp_peak(model)
    model.eval()
    initial = {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    if not initial or any(
        torch.count_nonzero(p).item() for n, p in initial.items() if ".lora_B." in n
    ):
        raise ValueError("Nonzero initial policy delta")
    gate, train, dev = [
        rows(folder / (s + ".jsonl")) for s in ("gate", "update", "dev")
    ]
    lengths = {r["id"]: r["lengths"] for r in rows(folder / "token_lengths.jsonl")}
    # The longest paired training case exercises the real memory budget before a full run.
    smoke = sorted(train, key=lambda r: max(lengths[r["id"]].values()), reverse=True)[
        :2
    ]
    receipts = [
        train_arm(
            model, tok, smoke, rule, arm, out / ("smoke_" + arm), choices, initial
        )
        for arm in ("gold", "gold_rule")
    ]
    if receipts[0]["initial"] != receipts[1]["initial"]:
        raise ValueError("Smoke starts differ")
    model.eval()
    records = []
    with v3.base_teacher_forward(model):
        for r in gate:
            evidence_ids = evidence_rollout(
                model, tok, tokens(tok, r, "public", rule), False, SEED
            )
            suffix = evidence_ids + tok.encode(SUFFIX, add_special_tokens=False)
            result = {
                "id": r["id"],
                "gold_label": r["gold"],
                "prefix_ids": evidence_ids,
                "citation_status": citation_status(
                    r["problem"], tok.decode(evidence_ids)
                ),
            }
            for view in ("blind", "blind_rule", "gold", "gold_rule"):
                result[view] = logits(
                    model, tokens(tok, r, view, rule) + suffix, choices
                ).tolist()
            append(out / "gate.jsonl", result)
            records.append(result)
    decision = admission(gate, records)
    save(out / "gate.json", decision)
    if not decision["passed"]:
        save(
            out / "status.json", {"status": "teacher_gate_failed", "formal_updates": 0}
        )
        return
    official_smoke(folder, out, model_dir, model, tok, dev, lengths)
    base = out / "base"
    base.mkdir()
    with v3.base_teacher_forward(model):
        evaluate(model, tok, dev, rule, choices, base)
    for arm in ("gold", "gold_rule"):
        dest = out / arm
        receipt = train_arm(model, tok, train, rule, arm, dest, choices, initial)
        if receipt["initial"] != receipts[0]["initial"]:
            raise ValueError("Nonidentical student start")
        evaluate(model, tok, dev, rule, choices, dest)
    save(
        out / "status.json",
        {
            "status": "ready_for_official_eval",
            "formal_cases_per_arm": len(train),
            "formal_steps_per_arm": (len(train) + 1) // 2,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        },
    )
    gc.collect()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args(argv)
    run(a.data, a.model, a.out)
