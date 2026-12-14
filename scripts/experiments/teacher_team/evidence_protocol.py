"""Independent or sequential evidence proposals for the official LongTutor task."""

import hashlib
import json
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import patch

from scripts.experiments.diagnoser_evidence.evidence import fields
from scripts.experiments.longtutor_reeval import run as archive

MODES = ("sequential", "independent", "replay")
DIRECTIONS = (
    "优先检查同知识点以往成功与失败的轨迹。",
    "优先检查重复错误、题型变化和反例。",
)
SCHEMA = (
    "本轮返回内部取证 JSON，首选和备选必须是两个不同的官方英文诊断。"
    "必填键为 first、alternative、distinction、refs。distinction 写出区分两类的观察。"
    "refs 为零至两项的数组，每项含 pos、qid、time、result、supports、claim。"
    "找到记录开头的 H编号 [题号]，将 H 后的数字原样填为整数 pos，将方括号内数字原样填为字符串 qid。"
    "time 和 result 抄同条记录中的时间和正误；supports 填所支持的候选，claim 说明依据和题型。"
    "找不到事件位置就提交空数组。"
)
VERDICT = (
    "回看公开历史并按官方格式提交完整 JSON。在 reason 写明可区分两个错因的具体记录；"
    "证据不足请说明局限。下列匿名草稿仅供核对，允许改选其他诊断。"
)


def indexed_prompt(user, events):
    header = "### INTERACTION HISTORY\n"
    block = "\n\n".join(events)
    prefix = header + block + "\n\n### CURRENT QUESTION\n"
    if not user.startswith(prefix):
        raise ValueError("Evidence index does not match the official visible history")
    marked = "\n\n".join(f"H{i} {event}" for i, event in enumerate(events, 1))
    return header + marked + user[len(header + block) :]


def parse_draft(text):
    try:
        draft = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(draft, dict):
        return None
    first, alt = draft.get("first"), draft.get("alternative")
    refs = draft.get("refs")
    if (
        first not in archive.LABELS
        or alt not in archive.LABELS
        or first == alt
        or not isinstance(draft.get("distinction"), str)
        or not draft["distinction"].strip()
        or not isinstance(refs, list)
        or len(refs) > 2
    ):
        return None
    clean = []
    for ref in refs:
        if (
            not isinstance(ref, dict)
            or type(ref.get("pos")) is not int
            or ref.get("supports") not in (first, alt)
            or any(
                not isinstance(ref.get(k), str) or not ref[k].strip()
                for k in ("qid", "time", "result", "claim")
            )
        ):
            return None
        clean.append(
            {k: ref[k] for k in ("pos", "qid", "time", "result", "supports", "claim")}
        )
    return {
        "first": first,
        "alternative": alt,
        "distinction": draft["distinction"],
        "refs": clean,
    }


def check_ref(ref, events):
    pos = ref["pos"]
    if not 1 <= pos <= len(events):
        return {"pos": pos, "status": "out_of_range"}
    raw = events[pos - 1]
    fact = fields(raw)
    try:
        when = datetime.fromisoformat(ref["time"])
    except ValueError:
        when = None
    if (
        not fact["qid"]
        or fact["date"] is None
        or fact["result"] not in ("正确", "错误")
    ):
        status = "unverifiable"
    elif (ref["qid"], when, ref["result"]) != (
        fact["qid"],
        fact["date"],
        fact["result"],
    ):
        status = "conflict"
    else:
        status = "verified"
    return {
        "pos": pos,
        "status": status,
        "source": raw,
        "qid": fact["qid"],
        "time": fact["date"].isoformat() if fact["date"] else None,
        "result": fact["result"],
    }


def validate_trace(trace, predictions, inputs, queries, official, mode, replay=None):
    """Recover every saved prediction using the pinned parser and its own raw verdict."""
    attempts = defaultdict(dict)
    finals = defaultdict(list)
    ordering = order_map(predictions)
    for row in archive.rows(trace):
        key, stage = row["key"], row["stage"]
        stages = attempts[key, row["attempt"]]
        if (
            key not in predictions
            or stage not in ((3,) if mode == "replay" else (1, 2, 3))
            or stage in stages
        ):
            raise ValueError("Unknown key, duplicate or unexpected stage in trace")
        stages[stage] = row
        if stage == 3 and "text" in row:
            if mode == "replay":
                pair = replay[key]
            else:
                if any(i not in stages or "text" not in stages[i] for i in (1, 2)):
                    raise ValueError("Verdict lacks one or both raw proposals")
                pair = [parse_draft(stages[i]["text"]) for i in (1, 2)]
            events = inputs[key]["history_info"][-200:]
            facts = [
                [check_ref(r, events) for r in d["refs"]] if d else [] for d in pair
            ]
            if (
                pair != row["draft_pair"]
                or ordering[key] != row["reverse"]
                or facts != row["fact_checks"]
                or row["usable_drafts"] != sum(d is not None for d in pair)
            ):
                raise ValueError("Verdict is inconsistent with original proposals")
            finals[key].append(row)
    for key, pred in predictions.items():
        history = finals[key]
        chosen = history[-1:] if pred["diagnosis"] else history[-5:]
        if len(chosen) != (1 if pred["diagnosis"] else 5):
            raise ValueError(f"Missing final response history: {key}")
        with patch.object(
            official,
            "chat_completion_with_retry",
            side_effect=[r["text"] for r in chosen],
        ):
            try:
                cfg = SimpleNamespace(
                    model=archive.BASE_NAME,
                    temperature=0,
                    max_completion_tokens=3000,
                    debug=False,
                )
                restored = official.process_one_sample(cfg, inputs[key], queries[key])
            except Exception as exc:
                if (
                    pred["diagnosis"]
                    or pred["reason"] != f"ERROR: {type(exc).__name__}: {exc}"
                ):
                    raise ValueError(
                        f"Official rejection differs from trace: {key}"
                    ) from exc
            else:
                if restored != pred:
                    raise ValueError(
                        f"Official prediction differs from raw verdict: {key}"
                    )
    return {key: rows[-1]["draft_pair"] for key, rows in finals.items()}


def replay_drafts(folder, expected, inputs, queries, official):
    receipt = archive.read_json(folder / "receipt.json")
    for name, filename in (
        ("settings", "settings.json"),
        ("trace", "turns.jsonl"),
        ("prediction", "team.jsonl"),
    ):
        if receipt[name] != archive.digest(folder / filename):
            raise ValueError("Changed replay source: " + filename)
    settings = archive.read_json(folder / "settings.json")
    if settings.get("evidence_mode") != "independent" or any(
        settings.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("Replay requires the same completed independent protocol")
    predictions = archive.prediction_rows(folder / "team.jsonl", expected["ids"])
    pairs = validate_trace(
        folder / "turns.jsonl", predictions, inputs, queries, official, "independent"
    )
    return pairs, receipt["trace"]


def generate(
    request, create, key, events, mode, reverse, record, replay=None, measure=None
):
    original = request["messages"]
    user = indexed_prompt(original[1]["content"], events)
    attempt = uuid.uuid4().hex

    def call(stage, instruction, **metadata):
        kw = dict(request)
        if instruction:
            system = original[0]
            if stage < 3:
                schema, tasks, _ = system["content"].partition("### TASKS")
                if not tasks:
                    raise ValueError("Missing official diagnosis definitions")
                definitions = "\n".join(
                    line for line in schema.splitlines() if line.startswith("- **")
                )
                system = dict(
                    system,
                    content="你负责根据公开历史提出错因候选。\n"
                    + definitions
                    + "\n"
                    + SCHEMA,
                )
            kw["messages"] = [
                system,
                dict(original[1], content=user + "\n\n" + instruction),
            ]
        if stage < 3:
            kw["max_completion_tokens"] = 512
        log = dict(
            key=key, attempt=attempt, stage=stage, started_at=time.time(), **metadata
        )
        start = time.monotonic()
        try:
            log["request_sent"] = False
            if measure:
                tokens = measure(kw["messages"])
                log["input_tokens_local"] = tokens
                if tokens + kw["max_completion_tokens"] > archive.EVAL["max_model_len"]:
                    raise ValueError(
                        "Full evidence request exceeds frozen context budget"
                    )
            log["request_sent"] = True
            response = create(**kw)
            if response.model != archive.BASE_NAME:
                raise ValueError("Role served by unexpected model")
            choice = response.choices[0]
            text = choice.message.content
            if not isinstance(text, str):
                raise TypeError("Missing model text")
            log.update(
                text=text,
                finish=choice.finish_reason,
                model=response.model,
                usage=response.usage.model_dump() if response.usage else None,
            )
            return response
        except Exception as exc:
            log["error_type"] = type(exc).__name__
            raise
        finally:
            record(dict(log, seconds=time.monotonic() - start))

    def propose(i, previous=None):
        prompt = DIRECTIONS[i]
        if previous is not None:
            prompt += "\n第一份草稿：" + json.dumps(
                previous, ensure_ascii=False, separators=(",", ":")
            )
        prompt += (
            "\n提交内部取证 JSON。first、alternative、supports 仅可填写："
            + " / ".join(archive.LABELS)
        )
        prompt += "。先找到相关记录，再复制 H 后的定位编号；pos 表示历史位置。"
        return parse_draft(call(i + 1, prompt).choices[0].message.content)

    if mode == "independent":
        with ThreadPoolExecutor(max_workers=2) as pool:
            pair = list(pool.map(propose, (0, 1)))
    elif mode == "sequential":
        first = propose(0)
        pair = [
            first,
            propose(1, first if first is not None else {"status": "unavailable"}),
        ]
    elif mode == "replay" and replay is not None:
        pair = replay[key]
    else:
        raise ValueError("Unknown or unbound evidence mode")
    envelopes = []
    checks = []
    for draft in pair:
        facts = [check_ref(ref, events) for ref in draft["refs"]] if draft else []
        envelope = {"draft": draft}
        if mode != "replay":
            # The complete source already appears at H[pos] in the same message.
            envelope["checks"] = [
                {k: v for k, v in fact.items() if k != "source"} for fact in facts
            ]
        envelopes.append(envelope)
        checks.append(facts)
    if reverse:
        envelopes.reverse()
    usable = sum(draft is not None for draft in pair)
    instruction = (
        VERDICT
        + "\n"
        + json.dumps(envelopes, ensure_ascii=False, separators=(",", ":"))
        if usable
        else None
    )
    return call(
        3,
        instruction,
        draft_pair=pair,
        fact_checks=checks,
        reverse=reverse,
        usable_drafts=usable,
    )


def order_map(ids):
    ordered = sorted(
        ids, key=lambda key: hashlib.sha256(("20261202|" + key).encode()).digest()
    )
    return {key: bool(i % 2) for i, key in enumerate(ordered)}
