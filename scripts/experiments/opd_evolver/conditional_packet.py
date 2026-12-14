"""Prepare, infer and score only changed prompts in the fixed 140-case comparison."""

import argparse
import errno
import os
import shutil
import socket
import sys
from pathlib import Path

from scripts.experiments.longtutor_reeval import run as ar
from scripts.experiments.opd_evolver import conditional_memory as mem


def prepare(result, tokenizer_dir, out, *, experience_for=None):
    from transformers import AutoTokenizer

    from scripts.experiments.opd_evolver.evidence_intervention import fingerprint

    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 for reproducible official messages")
    out.mkdir(parents=True, exist_ok=False)
    dev_m, rows = mem.packet(
        mem.DEV, "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
    )
    plan = ar.read_json(
        mem.checked(
            mem.CARD / "plan.json",
            "c7592213f6aad0ae75fe16ebe1afc8295bc9ef97311659ad0973482d91c0b101",
        )
    )
    for name, sha in plan["files"].items():
        mem.checked(mem.CARD / name, sha)
    pin = ar.read_json(
        mem.checked(mem.DEV / "base_model.json", dev_m["files"]["base_model.json"])
    )
    for name, sha in pin["config_and_tokenizer_sha256"].items():
        mem.checked(tokenizer_dir / name, sha)
    if any(
        (tokenizer_dir / n).exists()
        for n in ("chat_template.jinja", "chat_templates", "chat_template.json")
    ):
        raise ValueError("Tokenizer override")
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    official = ar.load_upstream(mem.CARD.resolve())
    ids = dev_m["ids"]
    card_rows = ar.prediction_rows(mem.CARD / "inputs.jsonl", ids)
    query = ar.prediction_rows(mem.CARD / "queries.jsonl", ids)
    audit = ar.index(ar.rows(mem.CARD / "audit.jsonl"), "id")
    decisions = ar.index(ar.rows(result / "decisions_before_answers.jsonl"), "id")
    if decisions.keys() != set(ids):
        raise ValueError("Incomplete retrieval decisions")
    if experience_for is None:
        rule = ar.read_json(
            mem.checked(
                mem.OLD / "bupt/pairs_24.json",
                "dc6a956b3fa799114305faa4c0bebc600d7a107a9f9fa9d6b1c9e2fffae1c276",
            )
        )["rule"]
        scope = ar.read_json(result / "training_memory.json")["scope"]
    else:
        rule = "时间边界与逐题历史引用，见冻结的实际提示"
    materials, receipt = [], []
    for key in ids:
        if experience_for is None:
            active = bool(scope and mem.triggers(mem.evidence(rows[key]), scope))
            addition = rule
        else:
            addition = experience_for(rows[key])
            active = addition is not None
            if addition != decisions[key]["text"]:
                raise ValueError("Different evidence message")
        if active != decisions[key]["active"]:
            raise ValueError("Attempted route differs from frozen decisions")
        if not active:
            continue
        card = card_rows[key]
        history = card["history_info"]
        if (
            history[:-1] != rows[key]["history_info"]
            or history[-1] != audit[key]["card"]
        ):
            raise ValueError("Different card or displaced history")
        item = dict(
            card, history_info=[*history[:-1], history[-1] + "\n诊断经验：" + addition]
        )
        before = official._build_prompts(card, query[key])
        after = official._build_prompts(item, query[key])
        if (
            fingerprint(before) != audit[key]["card_prompt"]
            or before[1].count(history[-1]) != 1
            or after
            != (before[0], before[1].replace(history[-1], item["history_info"][-1]))
            or official._sample_key(item) != key
        ):
            raise ValueError("Experience changed another part of the prompt")
        rendered = tok.apply_chat_template(
            official.build_messages(*after), tokenize=False, add_generation_prompt=True
        )
        size = len(tok.encode(rendered, add_special_tokens=False, truncation=False))
        if size + ar.EVAL["max_tokens"] > ar.EVAL["max_model_len"]:
            raise ValueError("Prompt exceeds pinned context")
        materials.append(item)
        receipt.append(
            {
                "id": key,
                "before": fingerprint(before),
                "after": fingerprint(after),
                "tokens": size,
            }
        )
    selected = [r["id"] for r in receipt]
    ar.write_rows(out / "inputs.jsonl", materials)
    ar.write_rows(out / "queries.jsonl", (query[k] for k in selected))
    ar.write_rows(out / "audit.jsonl", receipt)
    ar.write_json(
        out / "manifest.json", {"ids": selected, "vllm_version": dev_m["vllm_version"]}
    )
    shutil.copytree(
        mem.CARD / "upstream",
        out / "upstream",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copyfile(mem.DEV / "base_model.json", out / "base_model.json")
    ar.write_json(
        out / "binding.json",
        {
            "full_ids": ids,
            "source_decisions": ar.digest(result / "decisions_before_answers.jsonl"),
            "control": ar.digest(result / "card140.jsonl"),
            "active": len(selected),
            "rule": rule,
            "files": {
                p.relative_to(out).as_posix(): ar.digest(p)
                for p in out.rglob("*")
                if p.is_file()
            },
            "success": (
                "exploratory: beat both matched card and deterministic time-aware routing on all 140; positive question-cluster interval vs routing for a clear advantage; independent confirmation"
                if experience_for is not None
                else "exploratory: at least 7 net fixes vs matched card on 140 and positive QID cluster interval; independent confirmation before activation"
            ),
        },
    )


def verify(path):
    b = ar.read_json(path / "binding.json")
    for name, sha in b["files"].items():
        mem.checked(path / name, sha)
    ids = ar.read_json(path / "manifest.json")["ids"]
    if not ids or len(ids) != len(set(ids)) or b["active"] != len(ids):
        raise ValueError("Invalid generation panel")
    return b, ids


def verify_rendered(packet, ids):
    from scripts.experiments.opd_evolver.evidence_intervention import fingerprint

    official = ar.load_upstream(packet.resolve())
    query = ar.prediction_rows(packet / "queries.jsonl", ids)
    rows = ar.prediction_rows(packet / "inputs.jsonl", ids)
    audit = ar.index(ar.rows(packet / "audit.jsonl"), "id")
    for k in ids:
        if (
            official._sample_key(rows[k]) != k
            or fingerprint(official._build_prompts(rows[k], query[k]))
            != audit[k]["after"]
        ):
            raise ValueError(
                "Deployment interpreter produced a different official prompt"
            )


def generate(packet, model, out, port):
    from scripts.experiments.diagnosis_probe import eval_official_labels as ev
    from scripts.experiments.diagnosis_probe.opsd_train_replay import (
        check_no_linux_writer,
    )
    from scripts.experiments.gold_evidence_first import scale

    packet, model, out = packet.resolve(), model.resolve(), out.resolve()
    if os.getenv("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0")
    _, ids = verify(packet)
    verify_rendered(packet, ids)
    ev.check_base_directory(model)
    scale.verify_runtime(model, packet, Path(sys.executable))
    binding = {
        "packet": ar.digest(packet / "binding.json"),
        "model": ar.BASE_NAME,
        "settings": ar.EVAL,
        "n": len(ids),
        "runners": [ar.digest(Path(__file__)), ar.digest(Path(scale.__file__))],
    }
    pred = out / ar.BASE_NAME / f"official_{len(ids)}.jsonl"
    smoke = pred.with_name("official_2.jsonl")

    def infer(count):
        with socket.socket() as check:
            try:
                check.bind(("127.0.0.1", port))
            except OSError as exc:
                if count == 2 or exc.errno != errno.EADDRINUSE:
                    raise
                # The smoke server may have exited while its socket is still busy.
                check.bind(("127.0.0.1", 0))
            service_port = check.getsockname()[1]
        scale.infer(
            packet,
            model,
            out,
            Path(sys.executable),
            service_port,
            tests="queries.jsonl",
            include_base=True,
            base_only=True,
            require_valid_smoke=count == 2,
            run_sizes=(count,),
        )

    with ar.lock_output(out):
        if not (out / "settings.json").exists() and any(
            p.name != ".run.lock" for p in out.iterdir()
        ):
            raise ValueError("Unbound output")
        ar.bind_output(out, "settings.json", binding)
        check_no_linux_writer([pred, smoke])
        if (out / "receipt.json").exists():
            if ar.read_json(out / "receipt.json") != {
                **binding,
                "prediction": ar.digest(pred),
            }:
                raise ValueError("Completed receipt changed")
            ar.prediction_rows(pred, ids)
            return
        if not (out / "smoke.json").exists():
            if pred.exists() and pred != smoke:
                raise ValueError("Formal output predates smoke receipt")
            if smoke.exists():
                ev.recover_generation(smoke, ids[:2])
            infer(2)
            scale.check_predictions(smoke, ids[:2], require_valid_smoke=True)
            ar.write_json(
                out / "smoke.json", {"prediction": ar.digest(smoke), "ids": ids[:2]}
            )
        if ar.read_json(out / "smoke.json") != {
            "prediction": ar.digest(smoke),
            "ids": ids[:2],
        }:
            raise ValueError("Changed smoke outputs")
        if not pred.exists():
            staged = pred.with_suffix(".tmp")
            shutil.copyfile(smoke, staged)
            staged.replace(pred)
        if pred.exists():
            ev.recover_generation(pred, ids)
        if len(ar.prediction_rows(pred, ids, complete=False)) < len(ids):
            infer(len(ids))
        predictions = ar.prediction_rows(pred, ids)
        if any(ar.inference_failure(r) for r in predictions.values()):
            raise ValueError("Service failures require resume")
        ar.write_json(out / "receipt.json", dict(**binding, prediction=ar.digest(pred)))


def score(packet, result, generated, out):
    b, ids = verify(packet)
    receipt = ar.read_json(generated / "receipt.json")
    settings = ar.read_json(generated / "settings.json")
    if (
        receipt["packet"] != ar.digest(packet / "binding.json")
        or receipt["model"] != ar.BASE_NAME
        or receipt != {**settings, "prediction": receipt["prediction"]}
        or settings["n"] != len(ids)
    ):
        raise ValueError("Results belong to another run")
    pred = ar.prediction_rows(
        mem.checked(
            generated / ar.BASE_NAME / f"official_{len(ids)}.jsonl",
            receipt["prediction"],
        ),
        ids,
    )
    controls = ar.index(
        ar.rows(mem.checked(result / "card140.jsonl", b["control"])), "id"
    )
    if set(controls) != set(b["full_ids"]) or {
        k for k, r in controls.items() if r["active"]
    } != set(ids):
        raise ValueError("Changed comparison denominator")
    _, rows = mem.packet(
        mem.DEV, "4a661c28d70ee4992ac33a9173d1a6affcee3bb8a690be5c9d325295dcc1b861"
    )
    compared, summary = mem.score_panel(
        b["full_ids"],
        rows,
        {k: r["active"] for k, r in controls.items()},
        {k: r["gold"] for k, r in controls.items()},
        {k: r["always"] for k, r in controls.items()},
        {
            k: pred[k]["diagnosis"] if k in pred else r["always"]
            for k, r in controls.items()
        },
    )
    extra = {}
    if all("hard_prediction" in r for r in controls.values()):
        _, paired = mem.score_panel(
            b["full_ids"],
            rows,
            {k: r["active"] for k, r in controls.items()},
            {k: r["gold"] for k, r in controls.items()},
            {k: r["hard_prediction"] for k, r in controls.items()},
            {r["id"]: r["selective"] for r in compared},
        )
        extra = {
            "direct_rule": paired["arms"]["off"],
            "model_vs_direct_rule": paired["arms"]["selective"],
        }
    out.mkdir(exist_ok=False, parents=True)
    ar.write_rows(out / "matched.jsonl", compared)
    ar.write_json(
        out / "diagnosis.json",
        {
            "n": summary["n"],
            "changed": summary["active"],
            "card_for_all": summary["arms"]["off"],
            "same_card_plus_conditional_experience": summary["arms"]["selective"],
            "judge_calls": 0,
            **extra,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    for mode, names in (
        ("prepare", ("result", "tokenizer_dir", "out")),
        ("generate", ("packet", "model", "out")),
        ("score", ("packet", "result", "generated", "out")),
    ):
        sub = subs.add_parser(mode)
        for name in names:
            sub.add_argument(name, type=Path)
        if mode == "generate":
            sub.add_argument("--port", type=int, default=18091)
    args = vars(p.parse_args())
    mode = args.pop("mode")
    {"prepare": prepare, "generate": generate, "score": score}[mode](**args)
