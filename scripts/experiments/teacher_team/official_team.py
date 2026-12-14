"""Run the pinned LongTutor generator with a three-call, same-base tutor."""

import argparse
import hashlib
import json
import os
import time
import uuid
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from unittest.mock import patch
from urllib.request import urlopen

from scripts.experiments.diagnoser_evidence import evidence as fact_parser
from scripts.experiments.diagnosis_probe import eval_official_labels as protocol
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe.train_official_labels import (
    FROZEN_INPUTS,
    check_base_directory,
)
from scripts.experiments.longtutor_reeval import run as archive
from scripts.experiments.teacher_team import evidence_protocol as evidence
from scripts.run_pa_opsd_gold import verify_base

ROLES = (
    "本轮只给诊断草稿。根据公开历史判断最可能的错因，列出支持或削弱该判断的作答记录及依据。",
    "本轮只给教学草稿。复核初判，选定教学策略，给出学生可以执行的第一步。可以反驳初判。",
    "现在提交官方任务要求的完整 JSON。逐项回查原始历史，可推翻草稿。独立回答三个记忆问题、诊断并编写反馈。",
)


def prompt_hash(system, user):
    return hashlib.sha256(
        json.dumps([system, user], ensure_ascii=False).encode()
    ).hexdigest()


def generate_turns(request, create, keys, record):
    original = request["messages"]
    if [m["role"] for m in original] != ["system", "user"]:
        raise ValueError("Expected the two official LongTutor messages")
    key = keys[prompt_hash(*(m["content"] for m in original))]
    if (
        request["model"] != archive.BASE_NAME
        or request["temperature"] != 0
        or request["max_completion_tokens"] != 3000
    ):
        raise ValueError("Unexpected base model or decoding settings")
    attempt = uuid.uuid4().hex
    drafts = []
    for i, instruction in enumerate(ROLES):
        messages = [original[0], dict(original[1])]
        notes = "\n".join(
            f"阶段 {j} 的模型草稿：{text}" for j, text in enumerate(drafts, 1)
        )
        messages[1]["content"] += "\n\n" + notes + "\n" + instruction
        kwargs = dict(request, messages=messages)
        if i < 2:
            kwargs.pop("response_format", None)
            kwargs["max_completion_tokens"] = 512
        event = {"key": key, "attempt": attempt, "stage": i + 1}
        start = time.monotonic()
        try:
            response = create(**kwargs)
            if response.model != archive.BASE_NAME:
                raise ValueError(f"Unexpected model response from {response.model}")
            choice = response.choices[0]
            text = choice.message.content
            if not isinstance(text, str):
                raise TypeError("Missing role output")
            if i < 2 and not text.strip():
                raise ValueError("Empty intermediate role output")
            drafts.append(text)
            event.update(
                text=text,
                finish=choice.finish_reason,
                model=response.model,
                usage=response.usage.model_dump() if response.usage else None,
            )
        except Exception as exc:
            event["error_type"] = type(exc).__name__
            raise
        finally:
            record(dict(event, seconds=time.monotonic() - start))
    return response


def samples(bundle, manifest, smoke):
    if not smoke:
        return (
            list(archive.rows(bundle / "inputs.jsonl")),
            list(archive.rows(bundle / "gold.jsonl")),
            manifest["prompt_sha256"],
        )
    project = archive.ROOT
    repro = project / archive.REPRO
    audit = data.checked(
        project / "outputs/pa_opsd/official_diagnosis_420/inputs/audit.jsonl",
        FROZEN_INPUTS["audit.jsonl"],
    )
    rows = list(archive.rows(audit))
    chosen = [next(r for r in rows if r["gold"] == lab) for lab in archive.LABELS]
    hashes = {r["sample_id"]: r["prompt_sha256"] for r in chosen}
    indexes = archive.rows(
        data.checked(repro / "prompt_checks.jsonl", data.PROMPT_INDEX)
    )
    numbers = [r["row"] for r in indexes if r["_key"] in hashes]
    inputs = data.selected_lines(
        data.checked(repro / "gold_inputs.jsonl", data.HISTORIES), numbers
    )
    gold = data.selected_lines(
        data.checked(repro / "upstream" / archive.GOLD_FILE, data.GOLD), numbers
    )
    if len(numbers) != 4 or set(hashes) & set(manifest["ids"]):
        raise ValueError("Expected disjoint train smoke cohort")
    return list(inputs.values()), list(gold.values()), hashes


def verify_service(bundle, model, port):
    import psutil

    with urlopen(f"http://127.0.0.1:{port}/version", timeout=5) as response:
        version = json.load(response)["version"]
    if version != archive.VLLM_VERSION:
        raise ValueError(f"Unexpected running vLLM version: {version}")
    sockets = psutil.net_connections(kind="tcp")
    owners = {
        s.pid
        for s in sockets
        if s.status == "LISTEN" and s.laddr.ip == "127.0.0.1" and s.laddr.port == port
    }
    expected = archive.base_service_args(model, bundle, port)
    for pid in owners - {None}:
        cmd = psutil.Process(pid).cmdline()
        if "serve" in cmd and cmd[cmd.index("serve") :] == expected:
            return {"pid": pid, "version": version, "args": expected}
    raise ValueError("Listening process does not match the verified BF16 Qwen launcher")


def run(bundle, out, port, smoke, mode="legacy", replay_from=None):
    from openai import OpenAI

    bundle = bundle.resolve()
    manifest = protocol.dev_inputs(bundle)
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Set PYTHONHASHSEED=0 before launching")
    official = archive.load_upstream(bundle)
    import openai_helper

    inputs, annotations, hashes = samples(bundle, manifest, smoke)
    keys = {h: k for k, h in hashes.items()}
    queries = [
        {"_key": r["_key"], "memory": [{"query": q["query"]} for q in r["memory"]]}
        for r in annotations
    ]
    lookup = archive.index(queries, "_key")
    ids = [official._sample_key(r) for r in inputs]
    if len(keys) != len(ids) or set(ids) != set(hashes) or set(lookup) != set(ids):
        raise ValueError("Unmatched inputs, questions or prompt hashes")
    for key, row in zip(ids, inputs, strict=True):
        if prompt_hash(*official._build_prompts(row, lookup[key])) != hashes[key]:
            raise ValueError(f"Public prompt differs from cached base: {key}")

    if (mode == "replay") != (replay_from is not None):
        raise ValueError("--replay-from is required only for replay")
    extra = {}
    pairs = None
    if mode != "legacy":
        input_by_key = dict(zip(ids, inputs, strict=True))
        histories = {
            key: row["history_info"][-200:]
            for key, row in zip(ids, inputs, strict=True)
        }
        for key, row in zip(ids, inputs, strict=True):
            evidence.indexed_prompt(
                official._build_prompts(row, lookup[key])[1], histories[key]
            )
        reverse = evidence.order_map(ids)
        extra = {
            "evidence_mode": mode,
            "protocol_code": archive.digest(Path(evidence.__file__)),
            "parser_code": archive.digest(Path(fact_parser.__file__)),
        }
        if replay_from:
            pairs, source = evidence.replay_drafts(
                replay_from,
                {
                    "ids": ids,
                    "smoke": smoke,
                    "bundle": protocol.BUNDLE,
                    "prompt_sha256": hashes,
                    "protocol_code": extra["protocol_code"],
                    "parser_code": extra["parser_code"],
                    "code": archive.digest(Path(__file__)),
                    "base": archive.BASE_NAME,
                    "generation": archive.EVAL,
                    "draft_tokens": 512,
                },
                input_by_key,
                lookup,
                official,
            )
            extra["source_trace"] = source

    endpoint = f"http://127.0.0.1:{port}/v1"
    with (
        archive.lock_output(out),
        OpenAI(base_url=endpoint, api_key="EMPTY", max_retries=0) as client,
    ):
        card = next(m for m in client.models.list().data if m.id == archive.BASE_NAME)
        if (
            getattr(card, "parent", None)
            or getattr(card, "max_model_len", None) != archive.EVAL["max_model_len"]
        ):
            raise ValueError("Expected the original base service with full context")
        model = Path(card.root).resolve()
        service = verify_service(bundle, model, port)
        check_base_directory(model)
        verify_base(model, bundle / "base_model.json")
        if mode != "legacy":
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)

            def measure(messages):
                return len(
                    tokenizer.apply_chat_template(
                        messages, tokenize=True, add_generation_prompt=True
                    )
                )

        pin = archive.read_json(bundle / "base_model.json")
        for name, expected in (
            ("generation_config.json", pin["generation_config_sha256"]),
            ("model.safetensors.index.json", pin["weight_index_sha256"]),
        ):
            data.checked(model / name, expected)
        pred = out / "team.jsonl"
        if not (out / "settings.json").exists() and (
            pred.exists() or (out / "turns.jsonl").exists()
        ):
            raise ValueError("Unbound generation output")
        archive.bind_output(
            out,
            "settings.json",
            {
                "base": archive.BASE_NAME,
                "bundle": protocol.BUNDLE,
                "code": archive.digest(Path(__file__)),
                "ids": ids,
                "prompt_sha256": hashes,
                "smoke": smoke,
                "roles": list(ROLES)
                if mode == "legacy"
                else [*evidence.DIRECTIONS, evidence.VERDICT],
                **extra,
                "base_path": str(model),
                "service_args": service["args"],
                "service_version": service["version"],
                "generation": archive.EVAL,
                "draft_tokens": 512,
            },
        )
        if (out / "receipt.json").exists():
            receipt = archive.read_json(out / "receipt.json")
            for name, path in [
                ("settings", out / "settings.json"),
                ("prediction", pred),
                ("trace", out / "turns.jsonl"),
            ]:
                data.checked(path, receipt[name])
            archive.prediction_rows(pred, ids)
            return
        if pred.exists():
            protocol.recover_generation(pred, ids)
        with (out / "service_starts.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(service), file=log)
        archive.write_rows(out / "inputs.jsonl", inputs)
        archive.write_rows(out / "queries.jsonl", queries)
        lock = Lock()
        trace = out / "turns.jsonl"
        if trace.exists():
            archive.recover_prediction_tail(trace)

        def record(event):
            with lock, trace.open("a", encoding="utf-8") as log:
                print(json.dumps(event, ensure_ascii=False), file=log)

        create = client.chat.completions.create

        def complete(**kw):
            if mode == "legacy":
                return generate_turns(kw, create, keys, record)
            messages = kw["messages"]
            if (
                [m["role"] for m in messages] != ["system", "user"]
                or kw["model"] != archive.BASE_NAME
                or kw["temperature"] != 0
                or kw["max_completion_tokens"] != 3000
            ):
                raise ValueError("Unexpected official request")
            key = keys[prompt_hash(*(m["content"] for m in messages))]
            return evidence.generate(
                kw,
                create,
                key,
                histories[key],
                mode,
                reverse[key],
                record,
                pairs,
                measure,
            )

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(openai_helper, "_get_openai_client", lambda *_: client)
            )
            stack.enter_context(
                patch.object(
                    client.chat.completions,
                    "create",
                    complete,
                )
            )
            status = official.main(
                [
                    "--input",
                    str(out / "inputs.jsonl"),
                    "--tests",
                    str(out / "queries.jsonl"),
                    "--output",
                    str(pred),
                    "--model",
                    archive.BASE_NAME,
                    "--temperature",
                    "0",
                    "--max_tokens",
                    "3000",
                    "--workers",
                    "4",
                ]
            )
        rows = archive.prediction_rows(pred, ids)
        if status or any(archive.inference_failure(r) for r in rows.values()):
            raise RuntimeError(
                "Incomplete base service generation; see recorded attempts"
            )
        if smoke and not any(r["diagnosis"] for r in rows.values()):
            raise RuntimeError("All smoke generations failed official validation")
        if mode != "legacy":
            evidence.validate_trace(
                trace, rows, input_by_key, lookup, official, mode, pairs
            )
        archive.write_json(
            out / "receipt.json",
            {
                "settings": archive.digest(out / "settings.json"),
                "prediction": archive.digest(pred),
                "trace": archive.digest(trace),
                "samples": len(rows),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--mode", choices=("legacy", *evidence.MODES), default="legacy")
    parser.add_argument("--replay-from", type=Path)
    run(**vars(parser.parse_args()))
