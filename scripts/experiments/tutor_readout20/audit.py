"""Verify actual deployment tokens first, then attach independent local evidence."""

import hashlib
import json
import re
from collections import Counter

from tokenizers import Tokenizer

from . import (
    ARCH,
    B0,
    BASE,
    DEV,
    DK,
    EOS,
    GEN,
    GOLD,
    OFFICIAL,
    PINS,
    TOK,
    TOUR,
    UPSTREAM,
    dump,
    header,
    lines,
    measure,
    qid,
    read,
    rows,
    sha,
    witness,
)
from .history import KEYS, inspect, scope


def bind_hash(*fields):
    payload = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf8")).hexdigest()


def by_id(records, keys):
    index = {x["id"]: x for x in records}
    if len(index) != len(records) or set(index) != set(keys) or len(keys) != len(index):
        raise ValueError("duplicate, absent or extra id")
    return [index[k] for k in keys]


def source(group):
    if group == "h0":
        return B0
    if group == "b0smoke":
        return DK / "smoke_joint01"
    if re.fullmatch(r"b[0-5]", group):
        return TOUR / (group + "_fit01")
    # Explicit path relative to outputs/pa_opsd/, e.g. b1=.../b1_fit02.
    name, path = group.split("=", 1)
    assert re.fullmatch("[a-z][a-z0-9_]*", name)
    root = TOUR.parent.resolve()
    job = (root / path).resolve()
    assert job.is_relative_to(root) and job != root
    return job


def prompt(enc, messages):
    assert [m["role"] for m in messages] == ["system", "user"]
    chat = "".join(
        "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
        for m in messages
    )
    return enc.encode(chat + "<|im_start|>assistant\n", add_special_tokens=False).ids


def verify(answer, x, enc):
    assert x["id"] == answer["id"] and answer["prediction"] == x["prediction"]
    assert prompt(enc, x["public"]) == answer["prompt"], "public chat token mismatch"
    ids = answer["tokens"]
    assert len(ids) <= 192 and all(
        type(t) is int and t >= 0 and enc.id_to_token(t) is not None for t in ids
    )
    assert enc.decode(ids, skip_special_tokens=True) == answer["content"], (
        "generated text mismatch"
    )
    assert not EOS.intersection(ids[:-1]), "spurious tokens after EOS"
    # No inferred EOS or truncation repair. Empty texts and failed cases stay in the denominator.


def run(out, mode, *groups):
    assert mode in ("full", "smoke") and groups
    smoke = mode == "smoke"
    for f, h in PINS.items():
        assert sha(f) == h, f
    assert read(ARCH / "manifest.json")["upstream_commit"] == UPSTREAM
    assert set(read(GEN)["eos_token_id"]) == EOS
    dev, raw, refs = rows(DEV), rows(OFFICIAL), rows(GOLD)
    assert len(dev) == len({x["id"] for x in dev}) == len(raw) == len(refs) == 140
    assert (
        [x["id"] for x in dev] == [x["_key"] for x in raw] == [x["_key"] for x in refs]
    )
    assert len({qid(x) for x in dev}) == 92
    assert all(set(x) == {"public", "id", "prediction"} for x in dev)
    check = witness.verify()
    assert len(check) == 63 and set(check) == {
        qid(x) for x in dev if "image_" not in header(x)
    }
    n = 4 if smoke else 140
    enc = Tokenizer.from_file(str(TOK))
    canonical = [x["id"] for x in dev[:n]]
    prior = [scope(x, r) for x, r in zip(dev[:n], raw[:n], strict=True)]
    stamps = {
        "mode": mode,
        "n": n,
        "source": {str(f): h for f, h in PINS.items()},
        "upstream": UPSTREAM,
        "groups": {},
        "api": 0,
        "steps": 0,
        "formal_content": False,
    }
    by_group = {}
    for item in groups:
        name, job = item.split("=", 1)[0], source(item)
        assert name not in by_group
        f = job / "result/responses.jsonl"
        p = job / "payload/dev.jsonl"
        assert rows(p)[:n] == dev[:n] and len(rows(p)) in (n, 140)
        returned = read(job / "returned.json")
        assert returned["exit"] == 0 and returned["files"][
            "result/responses.jsonl"
        ] == sha(f)
        source_rows = rows(f)
        arr = by_id(source_rows, canonical)
        stamps["groups"][name] = {
            "path": str(job),
            "responses": sha(f),
            "dev": sha(p),
            "receipt": sha(job / "returned.json"),
            "original_order": [a["id"] for a in source_rows] == canonical,
        }
        if name == "h0":
            assert sha(f) == PINS[BASE] and not smoke
        if re.fullmatch(r"b[0-5]", name):
            receipt = read(job / "verified.json")
            assert job.parent.resolve() == TOUR.resolve()
            assert (
                receipt["passed"]
                and receipt["key"] == name
                and receipt["deterministic"]
            )
            assert receipt["sha"] == sha(f) and receipt["n"] == n
            assert receipt["steps"] == (1 if smoke else 32)
            if name == "b5":
                assert receipt["method"] == "evidence"
        for y, x in zip(arr, dev[:n], strict=True):
            verify(y, x, enc)
        by_group[name] = arr
    stamps["public_messages_checked"] = n * len(groups)
    stamps["prediction_fixed"] = True
    stamps["same_time_people"] = sum(bool(e["same"]) for e in prior)
    stamps["visible_facts_checked"] = sum(len(e["visible"]) for e in prior)
    stamps["answer_gold_exposed"] = False
    stamps["fixed_diagnosis"] = measure(
        [r["diagnosis"] for r in refs[:n]], [x["prediction"] for x in dev[:n]]
    )
    stamps["diagnosis_scope"] = (
        "诊断单项离线复核。分类是输入中固定的预测，正文不生成四分类。"
    )
    stamps["flags"] = {}
    stamps["slices"] = {}
    samples = []
    for name, arr in by_group.items():
        part = []
        for i, (x, e, y) in enumerate(zip(dev[:n], prior, arr, strict=True), 1):
            rec = inspect(x, e, y)
            part.append(
                dict(
                    i=i,
                    group=name,
                    id=x["id"],
                    q=qid(x),
                    text_only="image_" not in header(x),
                    key=bind_hash(qid(x), y["content"]),
                    question=header(x).split("\n知识点:", 1)[0],
                    content=y["content"],
                    ntokens=len(y["tokens"]),
                    stopped=bool(EOS.intersection(y["tokens"][-1:])),
                    predicted=x["prediction"],
                    **rec,
                )
            )
        if name == "h0":
            expected = rows(DK / "history_dev.jsonl")
            assert all(
                a["old"] == r["joint"] and a["id"] == r["id"]
                for a, r in zip(part, expected, strict=True)
            )
            assert {a["i"] for a in part if a["flags"]["praise_wrong"]} == {
                a["display"]
                for a in rows(DK / "praise_flags.jsonl")
                if a["arm"] == "joint"
            }
            assert (
                read(B0 / "audit.json")["diagnosis_fixed_offline"]
                == stamps["fixed_diagnosis"]
            )
        stamps["flags"][name] = {k: sum(a["flags"][k] for a in part) for k in KEYS}
        stamps["slices"][name] = {
            "n": len(part),
            "text": sum(a["text_only"] for a in part),
            "q": len({a["q"] for a in part}),
            "text_q": len({a["q"] for a in part if a["text_only"]}),
            "mean_length": sum(a["ntokens"] for a in part) / len(part),
            "no_eos": sum(not a["stopped"] for a in part),
            "reached_with_eos": sum(a["flags"]["cap"] and a["stopped"] for a in part),
            "prior_states": dict(
                Counter(x["state"] for a in part for x in a["refs"].values())
            ),
        }
        assert stamps["slices"][name]["text"] == (2 if smoke else 86)
        samples.extend(part)
    lines(out / "samples.jsonl", samples)
    lines(
        out / "review_history.jsonl",
        [
            {
                k: a[k]
                for k in (
                    "i",
                    "q",
                    "group",
                    "key",
                    "flags",
                    "refs",
                    "mentions",
                    "current_mentions",
                    "prefix",
                )
            }
            for a in samples
            if a["flags"]["outside"]
            or a["flags"]["only_wrong"]
            or a["flags"]["no_ref"]
            or a["flags"]["current_mentioned"]
            or a["flags"]["says_wrong_on_right"]
        ],
    )
    dump(out / "summary.json", stamps)
    print(mode, n, stamps["fixed_diagnosis"]["correct"], stamps["flags"])
