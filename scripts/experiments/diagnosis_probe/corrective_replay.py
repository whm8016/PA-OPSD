"""Continue the final OPSD adapter on verified train-only diagnostic contrasts."""

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path

from scripts.experiments.diagnosis_probe import eval_official_labels as ev
from scripts.experiments.diagnosis_probe import history_pairs as hp
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe import train_official_labels as baseline
from scripts.experiments.diagnosis_probe.opsd_train_replay import (
    CONFIG,
    check_no_linux_writer,
)
from scripts.experiments.longtutor_reeval import run as archive
from scripts.experiments.opd_evolver.evidence_intervention import WEIGHTS

ARM = "corrective_opsd"
TEACHER = hp.ROOT / "history_question_baselines/text/fold_predictions.jsonl"
TEACHER_SHA = "3d51a449527118a8e22c0ecdf99b1241bc8056eaf784f8a8034d732e556baf80"
REPLAY_SHA = "ba1fd208efb8a39bd76b73d5a56ef1bac074f784add91409e25ef004405d29cf"
TRAIN_SEED = 42
LR = 1e-5


def prepare(out, tokenizer):
    from tokenizers import Tokenizer

    source = hp.ROOT / "official_diagnosis_420/inputs"
    originals = baseline.load_inputs(source)
    ids = [r["sample_id"] for r in originals]
    teacher = archive.index(
        archive.rows(data.checked(TEACHER, TEACHER_SHA)), "sample_id"
    )
    finals = archive.prediction_rows(
        data.checked(hp.REPLAY / "official_opsd420/official_420.jsonl", REPLAY_SHA), ids
    )
    pin_path = data.checked(
        hp.ROOT / "gold_split_20261120/pa_opsd_gold_20261120/base_model.json",
        data.BASE_PIN,
    )
    tok = Tokenizer.from_file(
        str(
            data.checked(
                tokenizer / "tokenizer.json",
                archive.read_json(pin_path)["config_and_tokenizer_sha256"][
                    "tokenizer.json"
                ],
            )
        )
    )
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    labels = {l: encode(l) for l in archive.LABELS}
    if len({t[0] for t in labels.values()}) != 4 or teacher.keys() != set(ids):
        raise ValueError("Label prefixes or train cohort differ")
    if set(ids) & set(ev.dev_inputs(hp.OFFICIAL)["ids"]):
        raise ValueError("Train and development overlap")
    examples, pool = [], []
    for row in originals:
        k, gold = row["sample_id"], row["gold"]
        student, feedback = finals[k]["diagnosis"], teacher[k]["predictions"]["both"]
        if (
            gold != teacher[k]["gold"]
            or feedback not in labels
            or student not in {*labels, ""}
        ):
            raise ValueError("Unexpected diagnostic annotation")
        role = (
            "correct"
            if feedback == gold and student != gold
            else "protect"
            if student == gold and feedback != gold
            else "unused"
        )
        pool.append(
            {
                "id": k,
                "gold": gold,
                "student": student,
                "teacher": feedback,
                "fold": teacher[k]["fold"],
                "role": role,
                "selected": bool(student) and role != "unused",
            }
        )
        if not pool[-1]["selected"]:
            continue
        memory, failed = data.memory_prefix(finals[k])
        if failed:
            raise ValueError("Cannot replay an absent memory prefix")
        public = row["input_ids"][: row["prompt_tokens"]]
        # Use the final student's three public memory answers in canonical JSON.
        prefix = (
            json.dumps({"memory": memory}, ensure_ascii=False)[:-1] + ', "diagnosis": "'
        )
        tail = tok.decode(public[-12:], skip_special_tokens=False)
        chosen = labels[gold]
        suffix = encode(prefix)
        if (
            encode(tail + prefix + gold) != public[-12:] + suffix + chosen
            or len(public) + len(suffix) + len(chosen) > data.LIMIT
        ):
            raise ValueError("Invalid causal boundary or context length")
        examples.append(
            {
                "id": k,
                "gold": gold,
                "role": role,
                "prompt_tokens": len(public),
                "prefix": public + suffix,
                "chosen": chosen,
                "negative": labels[student if role == "correct" else feedback][0],
            }
        )
    if Counter(r["role"] for r in examples) != {"correct": 98, "protect": 41}:
        raise ValueError("Unexpected selection")
    out.mkdir(parents=True, exist_ok=False)
    archive.write_rows(out / "train.jsonl", examples)
    archive.write_rows(out / "selection.jsonl", pool)
    (out / "base_model.json").write_bytes(pin_path.read_bytes())
    archive.write_json(
        out / "plan.json",
        {
            "implementation": archive.digest(Path(__file__)),
            "source_predictions": REPLAY_SHA,
            "teacher": TEACHER_SHA,
            "adapter": WEIGHTS,
            "adapter_config": CONFIG,
            "train_ids": [r["id"] for r in examples],
            "label_tokens": labels,
            "files": {
                n: archive.digest(out / n)
                for n in ("train.jsonl", "selection.jsonl", "base_model.json")
            },
        },
    )


def objective(logits, chosen, negative):
    import torch.nn.functional as F

    z = logits.float()
    if z.ndim != 2 or len(z) != len(chosen) or int(chosen[0]) == negative:
        raise ValueError("Invalid label span or alternative")
    ce = F.cross_entropy(z, chosen)
    contrast = F.softplus(z[0, negative] - z[0, chosen[0]])
    return ce + contrast, ce, contrast


def effective_delta(before, after, scale):
    """Compute ||s*(B1 A1 - B0 A0)|| without allocating a dense projection."""
    import torch

    total = 0.0
    for a in before:
        if ".lora_A." not in a:
            continue
        b = a.replace(".lora_A.", ".lora_B.")
        # Express the difference via small parameter changes to avoid cancellation.
        b0, b1 = before[b].double(), after[b].double()
        a0, a1 = before[a].double(), after[a].double()
        left = torch.cat((b1 - b0, b0), dim=1)
        right = torch.cat((a1, a1 - a0), dim=0)
        total += (left.T.matmul(left) * right.matmul(right.T)).sum().item()
    return scale * max(0.0, total) ** 0.5


def train(packet, packet_sha, model_dir, adapter, out, smoke, smoke_dir=None):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.run_pa_opsd_gold import verify_base

    plan = archive.read_json(data.checked(packet / "plan.json", packet_sha))
    if plan["implementation"] != archive.digest(Path(__file__)):
        raise ValueError("Training entry changed")
    for n, h in plan["files"].items():
        data.checked(packet / n, h)
    data.checked(adapter / "adapter_config.json", CONFIG)
    data.checked(adapter / "adapter_model.safetensors", WEIGHTS)
    pin = data.checked(packet / "base_model.json", data.BASE_PIN)
    baseline.check_base_directory(model_dir)
    verify_base(model_dir, pin)
    data.checked(
        model_dir / "model.safetensors.index.json", archive.WEIGHT_INDEX_SHA256
    )
    rows = list(archive.rows(packet / "train.jsonl"))
    if [r["id"] for r in rows] != plan["train_ids"] or len(
        set(plan["train_ids"])
    ) != 139:
        raise ValueError("Wrong training examples")
    if smoke:
        rows = [
            max((r for r in rows if r["gold"] == l), key=lambda r: len(r["prefix"]))
            for l in archive.LABELS
        ]
    elif not smoke_dir or not check_receipt(smoke_dir, packet_sha, True):
        raise ValueError("Missing actual four-example update")
    elif archive.read_json(smoke_dir / "scoring_pass.json") != {
        "training": archive.digest(smoke_dir / "receipt.json"),
        "packet": packet_sha,
        "rows": 2,
        "judge": "deepseek-v4-flash",
        "bundle": ev.BUNDLE,
    }:
        raise ValueError("Short update has not passed official scoring")
    random.Random(TRAIN_SEED).shuffle(rows)
    setup = {
        "packet": packet_sha,
        "initial": WEIGHTS,
        "lr": LR,
        "seed": TRAIN_SEED,
        "smoke": smoke,
        "order": [r["id"] for r in rows],
    }
    with archive.lock_output(out):
        if not (out / "config.json").exists() and any(
            p.name != ".run.lock" for p in out.iterdir()
        ):
            raise ValueError("Training files have no settings binding")
        archive.bind_output(out, "config.json", setup)
        if (out / "receipt.json").exists():
            check_receipt(out, packet_sha, smoke)
            return
        baseline.configure_training_allocator(os.environ)
        torch.backends.cuda.enable_math_sdp(False)
        model = baseline.new_student(model_dir)
        reduce_mlp_peak(model, training_only=True)
        initial = load_file(str(adapter / "adapter_model.safetensors"))

        def load(values):
            set_peft_model_state_dict(model, values)
            actual = get_peft_model_state_dict(model)
            if actual.keys() != values.keys() or not all(
                torch.equal(actual[n].detach().cpu(), v.cpu())
                for n, v in values.items()
            ):
                raise ValueError("Adapter did not load exactly")

        load(initial)
        params = [p for p in model.parameters() if p.requires_grad]
        frozen = {
            n: p._version for n, p in model.named_parameters() if not p.requires_grad
        }
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
        checkpoint = out / "checkpoint.pt"
        steps = []
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["setup"] != setup:
                raise ValueError("Wrong continuation")
            load(state["adapter"])
            opt.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["gpu_rng"])
            steps = state["steps"]
            if [r["id"] for step in steps for r in step["losses"]] != setup["order"][
                : 4 * len(steps)
            ]:
                raise ValueError("Checkpoint cursor does not match the training order")
            del state
        model.train()
        for offset in range(4 * len(steps), len(rows), 4):
            batch = rows[offset : offset + 4]
            opt.zero_grad(set_to_none=True)
            losses = []
            for r in batch:
                chosen = torch.tensor(r["chosen"], device="cuda")
                x = torch.tensor([r["prefix"] + r["chosen"][:-1]], device="cuda")
                with (
                    torch.autograd.graph.save_on_cpu(pin_memory=True),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    z = model(
                        input_ids=x, use_cache=False, logits_to_keep=len(chosen)
                    ).logits[0]
                    loss, ce, margin = objective(z, chosen, r["negative"])
                (loss / len(batch)).backward()
                losses.append({"id": r["id"], "ce": ce.item(), "pair": margin.item()})
                del x, z, loss, ce, margin
            norm = torch.nn.utils.clip_grad_norm_(
                params, 1, error_if_nonfinite=True
            ).item()
            if not norm > 0:
                raise ValueError("No student gradient")
            opt.step()
            steps.append({"losses": losses, "grad_norm": norm})
            torch.save(
                {
                    "setup": setup,
                    "adapter": get_peft_model_state_dict(model),
                    "optimizer": opt.state_dict(),
                    "steps": steps,
                    "cpu_rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(),
                },
                out / "checkpoint.tmp",
            )
            (out / "checkpoint.tmp").replace(checkpoint)
        if any(
            frozen[n] != p._version for n, p in model.named_parameters() if n in frozen
        ):
            raise ValueError("Frozen base changed")
        model.save_pretrained(out / "adapter")
        final = load_file(str(out / "adapter/adapter_model.safetensors"))
        delta = (
            sum(
                (v.float() - initial[k].float()).square().sum().item()
                for k, v in final.items()
            )
            ** 0.5
        )
        if not 0 < delta < float("inf"):
            raise ValueError("No finite student parameter update")
        effective = effective_delta(initial, final, 2.0)
        if not 0 < effective < float("inf"):
            raise ValueError("No effective LoRA update")
        load(final)
        archive.write_rows(out / "steps.jsonl", steps)
        archive.write_json(
            out / "receipt.json",
            {
                "packet": packet_sha,
                "smoke": smoke,
                "steps": len(steps),
                "rows": len(rows),
                "lora_parameter_delta_l2": delta,
                "effective_weight_delta_frobenius": effective,
                "files": {
                    n: archive.digest(out / n)
                    for n in (
                        "adapter/adapter_model.safetensors",
                        "adapter/adapter_config.json",
                        "steps.jsonl",
                        "config.json",
                    )
                },
            },
        )


def check_receipt(directory, packet_sha, smoke):
    receipt = archive.read_json(directory / "receipt.json")
    if (receipt["packet"], receipt["smoke"], receipt["rows"], receipt["steps"]) != (
        packet_sha,
        smoke,
        4 if smoke else 139,
        1 if smoke else 35,
    ):
        raise ValueError("Invalid completed run")
    for n, h in receipt["files"].items():
        data.checked(directory / n, h)
    return receipt


def evaluate(bundle, packet_sha, trained, model_dir, out, port, smoke):
    import sys

    from scripts.experiments.gold_evidence_first import scale

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Launch evaluation with PYTHONHASHSEED=0")
    m = ev.dev_inputs(bundle)
    receipt = check_receipt(trained, packet_sha, smoke)
    scale.verify_runtime(model_dir, bundle, Path(sys.executable))
    with archive.lock_output(out):
        if not (out / "config.json").exists() and any(
            p.name != ".run.lock" for p in out.iterdir()
        ):
            raise ValueError("Evaluation files have no settings binding")
        archive.bind_output(
            out,
            "config.json",
            {
                "training": archive.digest(trained / "receipt.json"),
                "bundle": ev.BUNDLE,
                "smoke": smoke,
            },
        )
        # The upstream generator uses only the three queries from the tests file.
        queries = [
            {"_key": r["_key"], "memory": [{"query": i["query"]} for i in r["memory"]]}
            for r in archive.rows(bundle / "gold.jsonl")
        ]
        archive.write_rows(out / "public_queries.jsonl", queries)
        n = 2 if smoke else 140
        pred = out / ARM / f"official_{n}.jsonl"
        check_no_linux_writer([pred])
        binding = {
            "rows": n,
            "adapter": receipt["files"]["adapter/adapter_model.safetensors"],
            "packet": packet_sha,
            "bundle": ev.BUNDLE,
            "queries": archive.digest(out / "public_queries.jsonl"),
            "training": archive.digest(trained / "receipt.json"),
        }
        if (out / "generation.json").exists():
            if archive.read_json(out / "generation.json") != {
                **binding,
                "prediction": archive.digest(pred),
            }:
                raise ValueError("Completed generation no longer matches its receipt")
            return
        if pred.exists():
            ev.recover_generation(pred, m["ids"][:n])
        scale.infer(
            bundle.resolve(),
            model_dir.resolve(),
            out.resolve(),
            Path(sys.executable),
            port,
            adapter_paths={ARM: (trained / "adapter").resolve()},
            tests=str((out / "public_queries.jsonl").resolve()),
            require_valid_smoke=True,
            run_sizes=(n,),
        )
        archive.write_json(
            out / "generation.json",
            {
                **binding,
                "prediction": archive.digest(pred),
            },
        )


def score(bundle, packet_sha, trained, generated, out, smoke):
    from scripts.experiments.study_cards.frozen_base import JUDGE, URL, paced_judge

    provider = ev.judge_provider()
    if (provider.url, provider.model) != (URL, JUDGE):
        raise ValueError("Wrong official judge")
    m = ev.dev_inputs(bundle)
    receipt = check_receipt(trained, packet_sha, smoke)
    n = 2 if smoke else 140
    pred = generated / ARM / f"official_{n}.jsonl"
    stamp = generated / "generation.json"
    bound = archive.read_json(stamp)
    if (
        bound["packet"],
        bound["bundle"],
        bound["rows"],
        bound["training"],
        bound["adapter"],
        bound["prediction"],
    ) != (
        packet_sha,
        ev.BUNDLE,
        n,
        archive.digest(trained / "receipt.json"),
        receipt["files"]["adapter/adapter_model.safetensors"],
        archive.digest(pred),
    ):
        raise ValueError("Unexpected predictions for scoring")
    ev.score_predictions(
        bundle.resolve(),
        pred,
        out,
        archive.digest(stamp),
        m["ids"][:n],
        client_factory=lambda **options: paced_judge(out, **options),
    )
    metrics = archive.prediction_rows(out / "official.metrics.jsonl", m["ids"][:n])
    if archive.read_json(out / "judge_version.json")["response_model"] != JUDGE or any(
        str(r.get("content_reason", "")).startswith("worker_error:")
        for r in metrics.values()
    ):
        raise ValueError("Unexpected judge version or failed official scoring worker")
    if smoke:
        archive.write_json(
            trained / "scoring_pass.json",
            {
                "training": archive.digest(trained / "receipt.json"),
                "packet": packet_sha,
                "rows": 2,
                "judge": JUDGE,
                "bundle": ev.BUNDLE,
            },
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    for name, args in (
        ("prepare", ("out", "tokenizer")),
        ("train", ("packet", "model-dir", "adapter", "out")),
        ("evaluate", ("bundle", "trained", "model-dir", "out")),
        ("score", ("bundle", "trained", "generated", "out")),
    ):
        sub = actions.add_parser(name)
        for arg in args:
            sub.add_argument("--" + arg, type=Path, required=True)
        if name != "prepare":
            sub.add_argument("--packet-sha", required=True)
            sub.add_argument("--smoke", action="store_true")
        if name == "train":
            sub.add_argument("--smoke-dir", type=Path)
        if name == "evaluate":
            sub.add_argument("--port", type=int, default=8194)
    opts = vars(cli.parse_args())
    globals()[opts.pop("action")](**opts)
