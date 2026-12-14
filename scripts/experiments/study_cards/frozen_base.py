"""Paired official dev140 inference with a strictly historical study card."""

import argparse
import os
import shutil
import socket
import sys
import threading
import time
from collections import Counter
from itertools import groupby
from pathlib import Path

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.diagnosis_probe import eval_official_labels as ev
from scripts.experiments.diagnosis_probe import official_labels as data
from scripts.experiments.diagnosis_probe.opsd_train_replay import check_no_linux_writer
from scripts.experiments.gold_evidence_first import scale
from scripts.experiments.longtutor_reeval import run as archive
from scripts.experiments.opd_evolver.evidence_intervention import fingerprint
from scripts.experiments.opd_evolver.slow_cycle_data import OFFICIAL

BASE_SCORES = Path(
    "outputs/pa_opsd/official_opsd420_55053_20261209_r1/base_official_paced"
)
METRICS_SHA = "197a8a01b76e736fdab368f7e32d8e3d517a4b209a149bae647211f552d34ed7"
JUDGE = "deepseek-v4-flash"
URL = "https://myai.bupt.edu.cn/llm-gw/v1"


def study_card(question, history):
    current = fields(question)
    tags = set(current["concepts"])
    now = current["date"]
    if not now:
        raise ValueError("Missing question timestamp")
    hits = []
    tied = 0
    for pos, text in enumerate(history, 1):
        past = fields(text)
        when = past["date"]
        if not when or when > now:
            raise ValueError("Missing timestamp or future record")
        if when == now:
            tied += 1
        elif tags.intersection(past["concepts"]) and past["result"] in ("正确", "错误"):
            hits.append((when, past["result"], pos))
    hits.sort(reverse=True)
    correct = [when for when, result, _ in hits if result == "正确"]
    prefix = "学情卡（仅统计此前与当前题至少共享一个知识点且有正误的作答）\n"
    if not hits:
        summary = "符合条件的记录为0条，正确率、距上次答对时间和连续正误均无数据。"
    else:
        summary = (
            f"共{len(hits)}次，答对{len(correct)}次（{len(correct) / len(hits):.0%}）。"
        )
        if correct:
            minutes = (now - correct[0]).total_seconds() / 60
            gap = f"{minutes:.1f}分钟" if minutes < 1440 else f"{minutes / 1440:.1f}天"
            summary += f"最近一次答对距今约{gap}。"
        else:
            summary += "这些记录中未见答对。"
        last, streak = hits[0][1], 0
        for _, simultaneous in groupby(hits, key=lambda h: h[0]):
            results = [h[1] for h in simultaneous]
            if last not in results:
                break
            if any(r != last for r in results):
                streak = None
                break
            streak += len(results)
        summary += (
            "同刻有不同正误，连续次数无法确定。"
            if streak is None
            else f"最近连续{streak}次均为{last}。"
        )
    return prefix + summary, {
        "source_positions": [h[2] for h in hits],
        "excluded_same_time": tied,
    }


def public_pair(row, reference, upstream, expected):
    public = {k: row[k] for k in ("uid", "_key", "question_info", "history_info")}
    query = {
        "_key": row["_key"],
        "memory": [{"query": q["query"]} for q in reference["memory"]],
    }
    history = public["history_info"]
    original = upstream._build_prompts(public, query)
    if (
        len(history) != 199
        or len(query["memory"]) != 3
        or upstream._sample_key(public) != row["_key"]
        or fingerprint(original) != expected
    ):
        raise ValueError("Frozen base prompt or sample identity changed")
    card, audit = study_card(public["question_info"], history)
    item = dict(public, history_info=[*history, card])
    prompt = upstream._build_prompts(item, query)
    prefix = "### INTERACTION HISTORY\n" + "\n\n".join(history)
    if not original[1].startswith(prefix) or prompt != (
        original[0],
        prefix + "\n\n" + card + original[1][len(prefix) :],
    ):
        raise ValueError("Card displaced history or changed the official task")
    return (
        item,
        query,
        prompt,
        dict(audit, card=card, plain_prompt=expected, card_prompt=fingerprint(prompt)),
    )


def prepare(bundle, packet, tokenizer):
    from transformers import AutoTokenizer

    manifest = ev.dev_inputs(bundle)
    for name, sha in archive.read_json(bundle / "base_model.json")[
        "config_and_tokenizer_sha256"
    ].items():
        data.checked(tokenizer / name, sha)
    if any(
        (tokenizer / n).exists()
        for n in ("chat_template.jinja", "chat_templates", "chat_template.json")
    ):
        raise ValueError("Unexpected chat template override")
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True)
    ids = manifest["ids"]
    if len(ids) != len(set(ids)) or len(ids) != 140:
        raise ValueError("Expected fixed dev140")
    samples = archive.prediction_rows(bundle / "inputs.jsonl", ids)
    gold = archive.prediction_rows(bundle / "gold.jsonl", ids)
    preds = archive.prediction_rows(bundle / "base.jsonl", ids)
    baseline = archive.prediction_rows(
        data.checked(BASE_SCORES / "official.metrics.jsonl", METRICS_SHA), ids
    )
    settings = archive.read_json(BASE_SCORES / "settings.json")
    if (
        settings["bundle"],
        settings["pred"],
        settings["gold"],
        settings["scorer"],
        settings["temperature"],
        settings["model"],
        settings["base_url"],
        archive.read_json(BASE_SCORES / "judge_version.json")["response_model"],
    ) != (
        ev.BUNDLE,
        manifest["files"]["base.jsonl"],
        manifest["files"]["gold.jsonl"],
        manifest["files"]["upstream/compute_ai_tutor_eval_metrics.py"],
        0,
        JUDGE,
        URL,
        JUDGE,
    ):
        raise ValueError("Baseline scoring protocol differs")
    upstream = archive.load_upstream(bundle)
    inputs, queries, audits = [], [], []
    for k in ids:
        if (
            baseline[k]["diagnosis_gold"] != gold[k]["diagnosis"]
            or baseline[k]["diagnosis_pred"] != preds[k]["diagnosis"]
        ):
            raise ValueError("Cached official scoring mismatched")
        item, query, prompt, audit = public_pair(
            samples[k], gold[k], upstream, manifest["prompt_sha256"][k]
        )
        rendered = tok.apply_chat_template(
            upstream.build_messages(*prompt), tokenize=False, add_generation_prompt=True
        )
        length = len(tok.encode(rendered, add_special_tokens=False, truncation=False))
        if length + archive.EVAL["max_tokens"] > archive.EVAL["max_model_len"]:
            raise ValueError(f"Context overflow: {k} {length} + generation budget")
        inputs.append(item)
        queries.append(query)
        audits.append(dict(audit, id=k, tokens=length))
    packet.mkdir(parents=True, exist_ok=False)
    for name in manifest["files"]:
        if name.startswith("upstream/"):
            dest = packet / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(bundle / name, dest)
    archive.write_rows(packet / "inputs.jsonl", inputs)
    archive.write_rows(packet / "queries.jsonl", queries)
    archive.write_rows(packet / "audit.jsonl", audits)
    archive.write_json(packet / "manifest.json", {"ids": ids})
    archive.write_json(
        packet / "plan.json",
        {
            "bundle": ev.BUNDLE,
            "baseline_metrics": METRICS_SHA,
            "inference": manifest["inference"],
            "implementation": archive.digest(Path(__file__)),
            "runner": archive.digest(Path(scale.__file__)),
            "scoring_entry": archive.digest(Path(ev.__file__)),
            "files": {
                p.relative_to(packet).as_posix(): archive.digest(p)
                for p in packet.rglob("*")
                if p.is_file()
            },
        },
    )


def verify(bundle, packet):
    manifest = ev.dev_inputs(bundle)
    plan = archive.read_json(packet / "plan.json")
    if (
        plan["bundle"],
        plan["baseline_metrics"],
        plan["implementation"],
        plan["runner"],
        plan["scoring_entry"],
    ) != (
        ev.BUNDLE,
        METRICS_SHA,
        archive.digest(Path(__file__)),
        archive.digest(Path(scale.__file__)),
        archive.digest(Path(ev.__file__)),
    ):
        raise ValueError("Protocol or runner changed")
    for name, sha in plan["files"].items():
        data.checked(packet / name, sha)
    if archive.read_json(packet / "manifest.json")["ids"] != manifest["ids"]:
        raise ValueError("Changed sample identities")
    return manifest["ids"]


def generate(bundle, packet, out, model, port, count):
    ids = verify(bundle, packet)[:count]
    ev.check_base_directory(model)
    scale.verify_runtime(model, bundle, Path(sys.executable))
    binding = {
        "plan": archive.digest(packet / "plan.json"),
        "base": data.BASE_PIN,
        "count": count,
    }
    pred = out / archive.BASE_NAME / f"official_{count}.jsonl"
    with archive.lock_output(out):
        if not (out / "settings.json").exists() and any(
            p.name != ".run.lock" for p in out.iterdir()
        ):
            raise ValueError("Unbound predictions directory")
        archive.bind_output(out, "settings.json", binding)
        check_no_linux_writer([pred])
        if (out / "generation.json").exists():
            if archive.read_json(out / "generation.json") != dict(
                binding, prediction=archive.digest(pred)
            ):
                raise ValueError("Changed generation receipt or predictions")
            return
        if pred.exists():
            ev.recover_generation(pred, ids)
        with socket.socket() as port_check:
            port_check.bind(("127.0.0.1", port))
        scale.infer(
            packet,
            model,
            out,
            Path(sys.executable),
            port,
            tests="queries.jsonl",
            include_base=True,
            base_only=True,
            require_valid_smoke=True,
            run_sizes=(count,),
        )
        archive.prediction_rows(pred, ids)
        archive.write_json(
            out / "generation.json", dict(binding, prediction=archive.digest(pred))
        )


def paced_judge(out, **kwargs):
    import openai

    client = openai.OpenAI(**kwargs)
    submit = client.chat.completions.create
    lock = threading.Lock()
    stopped = threading.Event()

    def paced(**request):
        with lock:
            if stopped.is_set():
                raise SystemExit("Judge transport already stopped")
            for attempt in range(1, 7):
                time.sleep(3)
                try:
                    response = submit(**request)
                    choices = getattr(response, "choices", None)
                    if (
                        not choices
                        or choices[0].finish_reason
                        in ("aborted", "insufficient_system_resource")
                        or not getattr(choices[0].message, "content", None)
                    ):
                        raise ValueError("Gateway returned no usable response")
                    return response
                except (openai.APIError, ValueError) as exc:
                    with (out / "transport_retries.log").open(
                        "a", encoding="utf8"
                    ) as log:
                        print(time.time(), type(exc).__name__, attempt, file=log)
                    status = getattr(exc, "status_code", None)
                    if attempt == 6 or (
                        isinstance(status, int) and status < 500 and status != 429
                    ):
                        # LongTutor catches ordinary Exceptions as incorrect matches.
                        stopped.set()
                        raise SystemExit(
                            "Official scoring interrupted by a gateway failure"
                        ) from exc
                    delay = getattr(getattr(exc, "response", None), "headers", {}).get(
                        "retry-after", ""
                    )
                    time.sleep(max(60, int(delay) if delay.isdigit() else 0))

    client.chat.completions.create = paced
    return client


def score(bundle, packet, generation, out, count):
    ids = verify(bundle, packet)[:count]
    provider = ev.judge_provider()
    receipt = archive.read_json(generation / "generation.json")
    pred = generation / archive.BASE_NAME / f"official_{count}.jsonl"
    if (provider.model, provider.url) != (JUDGE, URL) or receipt != {
        "plan": archive.digest(packet / "plan.json"),
        "count": count,
        "base": data.BASE_PIN,
        "prediction": archive.digest(pred),
    }:
        raise ValueError("Unmatched judge or generations")
    baseline = archive.prediction_rows(
        data.checked(BASE_SCORES / "official.metrics.jsonl", METRICS_SHA),
        archive.read_json(packet / "manifest.json")["ids"],
    )
    ev.score_predictions(
        bundle,
        pred,
        out,
        receipt["prediction"],
        ids,
        client_factory=lambda **options: paced_judge(out, **options),
    )
    version = archive.read_json(out / "judge_version.json")["response_model"]
    if version != JUDGE and not (
        version is None and all(not r["content"].strip() for r in archive.rows(pred))
    ):
        raise ValueError("Unexpected response model")
    cards = archive.prediction_rows(out / "official.metrics.jsonl", ids)
    paired = []
    for k in ids:
        a, b = baseline[k], cards[k]
        if a["diagnosis_gold"] != b["diagnosis_gold"] or any(
            str(r.get("content_reason")).startswith("worker_error:") for r in (a, b)
        ):
            raise ValueError("Gold mismatch or scoring worker failure")
        paired.append(
            {
                "id": k,
                "gold": a["diagnosis_gold"],
                "plain": a["diagnosis_pred"],
                "card": b["diagnosis_pred"],
                "plain_correct": a["diagnosis_correct"],
                "card_correct": b["diagnosis_correct"],
            }
        )
    archive.write_rows(out / "paired.jsonl", paired)
    counts = {
        arm: dict(Counter((r["gold"] + " -> " + (r[arm] or "(empty)")) for r in paired))
        for arm in ("plain", "card")
    }
    archive.write_json(out / "paired_confusions.json", {"n": len(paired), **counts})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, extra in (
        ("prepare", ["tokenizer"]),
        ("generate", ["out", "model"]),
        ("score", ["out", "generation"]),
    ):
        cmd = commands.add_parser(name)
        cmd.add_argument("--bundle", type=Path, default=OFFICIAL)
        for arg in ["packet", *extra]:
            cmd.add_argument("--" + arg, type=Path, required=True)
        if name != "prepare":
            cmd.add_argument("--count", type=int, choices=(2, 140), default=2)
        if name == "generate":
            cmd.add_argument("--port", type=int, default=18062)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Launch with PYTHONHASHSEED=0")
    args = {k: v.resolve() if isinstance(v, Path) else v for k, v in args.items()}
    {"prepare": prepare, "generate": generate, "score": score}[action](**args)


if __name__ == "__main__":
    main()
