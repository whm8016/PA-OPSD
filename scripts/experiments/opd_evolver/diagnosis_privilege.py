"""Matched four-action hard-label CE and two fixed-teacher OPSD arms."""

import argparse
from importlib.metadata import version
from itertools import pairwise
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from scripts.experiments.action_distillation import provenance

from . import diagnosis_privilege_data as data
from . import slow_cycle as slow
from .slow_cycle_data import SEED, digest, read, rows, save, write_rows
from .slow_cycle_score import free_eval

GOLD_COMPARISON = ("ce", "gold")


def lora_effective_norm(model):
    # With B initialized to zero, the effective update is (alpha/r) * B@A.
    # Tr((AAᵀ)(BᵀB)) gives its squared Frobenius norm without allocating dense updates.
    total = 0.0
    for layer in model.modules():
        if hasattr(layer, "lora_A") and "default" in layer.lora_A:
            a = layer.lora_A["default"].weight.detach().cpu().double()
            b = layer.lora_B["default"].weight.detach().cpu().double()
            total += (
                float(((a @ a.T) * (b.T @ b)).sum()) * layer.scaling["default"] ** 2
            )
    return total**0.5


def matched_update(
    model, tok, records, dest, choices, initial, expected_start, *, arms=data.ARMS
):
    for arm in arms:
        receipt = slow.train_arm(
            model,
            tok,
            records,
            None,
            arm,
            dest / arm,
            choices,
            initial,
            encode=data.tokens,
            hard_labels=arm == "ce",
        )
        if receipt["initial"] != expected_start:
            raise ValueError("Student initialization changed")
        if arms == GOLD_COMPARISON:
            effective = lora_effective_norm(model)
            if not 0 < effective < float("inf"):
                raise ValueError("No finite effective LoRA update")
            receipt["effective_lora_delta_frobenius"] = effective
            save(dest / arm / "receipt.json", receipt)


def train(folder, model_dir, out, *, two_arm=False, smoke_only=False):
    arms = GOLD_COMPARISON if two_arm else data.ARMS
    out.mkdir(parents=True, exist_ok=False)
    save(out / "status.json", {"status": "preflight"})
    cfg = slow.checked_data(folder)
    if cfg.get("experiment") != "diagnosis_privilege_v1":
        raise ValueError("Wrong training bundle")
    provenance.verified_base(folder, model_dir)
    save(
        out / "environment.json",
        {
            "packages": {
                k: version(k) for k in ("torch", "peft", "transformers", "accelerate")
            },
            "device": torch.cuda.get_device_name(),
            "input_manifest": digest(folder / "manifest.json"),
            "seed": SEED,
            "accumulation": 2,
            "epochs": 1,
            "learning_rate": 1e-5,
            "arms": list(arms),
            "smoke_only": smoke_only,
        },
    )
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    choices = slow.label_ids(tok)
    set_seed(SEED)
    model = slow.attach(
        AutoModelForCausalLM.from_pretrained(
            model_dir,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
            device_map={"": 0},
        )
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    slow.reduce_mlp_peak(model)
    initial = {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if p.requires_grad
    }
    b = [p for n, p in initial.items() if ".lora_B." in n]
    if not b or any(p.count_nonzero().item() for p in b):
        raise ValueError("Initial adapter is not a zero update")
    expected_start = slow.v3.fresh_lora_hash(model)
    train_rows, dev = rows(folder / "update.jsonl"), rows(folder / "dev.jsonl")
    lengths = {r["id"]: r["lengths"] for r in rows(folder / "token_lengths.jsonl")}
    if two_arm:
        smoke_rows = sorted(
            train_rows, key=lambda r: lengths[r["id"]]["gold"], reverse=True
        )[:2]
    else:
        longest = sorted(
            train_rows, key=lambda r: max(lengths[r["id"]].values()), reverse=True
        )
        smoke_rows = [longest[0], next(r for r in longest[1:] if r["facts"])]
    smoke_dir = out / "smoke"
    smoke_dir.mkdir()
    matched_update(
        model, tok, smoke_rows, smoke_dir, choices, initial, expected_start, arms=arms
    )
    smoke_readout = {}
    if two_arm:
        from peft.utils.save_and_load import (
            load_peft_weights,
            set_peft_model_state_dict,
        )

        for arm in arms:
            adapter = smoke_dir / arm / "adapter"
            receipt = read(smoke_dir / arm / "receipt.json")
            set_peft_model_state_dict(model, load_peft_weights(adapter, device="cpu"))
            if slow.v3.fresh_lora_hash(model) != receipt["final"]:
                raise ValueError("Reloaded smoke adapter differs from trained weights")
            result = slow.official_smoke(
                folder,
                smoke_dir / arm,
                model_dir,
                model,
                tok,
                dev,
                lengths,
                require_parse=False,
            )
            smoke_readout[arm] = {
                "total": result["total"],
                "valid_diagnoses": result["total"]
                - sum(r[-1] for r in result["matrix"]),
            }
    else:
        slow.official_smoke(folder, out, model_dir, model, tok, dev, lengths)
    if two_arm:
        save(
            out / "status.json",
            {
                "status": "smoke_completed",
                "arms": list(arms),
                "train_ids": [r["id"] for r in smoke_rows],
                "steps_per_arm": 1,
                "official_readout": smoke_readout,
            },
        )
        if not smoke_only and any(
            r["valid_diagnoses"] == 0 for r in smoke_readout.values()
        ):
            raise ValueError(
                "Official smoke could not parse any diagnosis in at least one arm"
            )
    if smoke_only:
        return
    save(
        out / "status.json",
        {"status": "training", "verified_smoke_ids": [r["id"] for r in smoke_rows]},
    )
    matched_update(
        model, tok, train_rows, out, choices, initial, expected_start, arms=arms
    )
    save(
        out / "status.json",
        {
            "status": "ready_for_official_eval",
            "rows_per_arm": len(train_rows),
            "steps_per_arm": (len(train_rows) + 1) // 2,
        },
    )


def score(folder, run, *, eval_arms=("base", *data.ARMS)):
    dev = rows(folder / "dev.jsonl")
    keys = [r["id"] for r in dev]
    paired = [{"id": r["id"], "gold_label": r["gold"]} for r in dev]
    scores = {}
    for arm in eval_arms:
        marker = read(run / f"official_{arm}.json")
        path = run / marker["directory"] / "predictions.jsonl"
        if digest(path) != marker["sha256"]:
            raise ValueError("Predictions changed")
        records = rows(path)
        by_id = {r["_key"]: r.get("diagnosis") for r in records}
        if len(keys) != 140 or len(records) != len(keys) or by_id.keys() != set(keys):
            raise ValueError("Incomplete predictions")
        guesses = [by_id[k] for k in keys]
        scores[arm] = slow.metrics(dev, guesses)
        for row, prediction in zip(paired, guesses, strict=True):
            row[arm] = prediction
    comparisons = {}
    for a, b in pairwise(eval_arms):
        fixed = [r["id"] for r in paired if r[a] != r["gold_label"] == r[b]]
        lost = [r["id"] for r in paired if r[a] == r["gold_label"] != r[b]]
        comparisons[f"{b}_vs_{a}"] = {
            "delta_macro_f1": scores[b]["macro_f1"] - scores[a]["macro_f1"],
            "corrected": len(fixed),
            "regressed": len(lost),
            "corrected_ids": fixed,
            "regressed_ids": lost,
        }
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=run) as tmp:
        path = Path(tmp) / "paired.jsonl"
        write_rows(path, paired)
        path.replace(run / "paired.jsonl")
    save(
        run / "scores.json",
        {"scope": "诊断单项离线复核", "arms": scores, "comparisons": comparisons},
    )
    save(
        run / "status.json",
        {"status": "development_evaluated", "denominator": len(keys)},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train", "evaluate"))
    parser.add_argument(
        "--two-arm", action="store_true", help="Train only CE and Gold KL"
    )
    for k in ("data", "model", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    a = parser.parse_args(argv)
    if a.phase in ("smoke", "train"):
        train(
            a.data,
            a.model,
            a.out,
            two_arm=a.two_arm or a.phase == "smoke",
            smoke_only=a.phase == "smoke",
        )
    else:
        if a.two_arm:
            parser.error("Evaluation reads the selected arms from the training run")
        env = read(a.out / "environment.json")
        if env["input_manifest"] != digest(a.data / "manifest.json"):
            raise ValueError("Training and evaluation data differ")
        arms = tuple(env.get("arms", data.ARMS))
        if arms not in (GOLD_COMPARISON, data.ARMS):
            raise ValueError("Unexpected training arms")
        eval_arms = arms if arms == GOLD_COMPARISON else ("base", *arms)
        free_eval(a.data, a.out, a.model, privilege=True, eval_arms=eval_arms)
        score(a.data, a.out, eval_arms=eval_arms)
