"""Prove that each archived open review was requested on this exact public draft."""

import shutil
from collections import Counter

from ..dk_teacher128.inputs import get, validate
from . import BASE, DK, lines, read, rows, sha
from .core import digest
from .qualify import qualify, review_prompt

PINS = {
    "review/jobs.json": "9a4050445d1894334c56b13f029548dd9d79be84c16e12d711addfef091874fa",
    "review_retry/jobs.json": "9a4050445d1894334c56b13f029548dd9d79be84c16e12d711addfef091874fa",
    "draft01/result/draft.jsonl": "e7bac47bd8b7b4d5bf79653d2cf3c6e87a55b251bb6894540b536c132a553989",
    "draft01/result/done.json": "52e44898b099f3e50ffe8658744adb5813b808a4d14e9a0a8bd448a27fcb1adc",
    "draft01/payload/fit.jsonl": "ea901654a7b6ab8d5e78bb537c87dd1d9a09c38feef4cfab5395e291843514cb",
    "review_topics.jsonl": "062e1deee20dcc6f5c5208c6e08341ddb47dc94014e783117941f28c5eb27078",
}


def verify_archive(out, fit, drafts, reviews, tok):
    assert all(sha(DK / k) == v for k, v in PINS.items())
    assert rows(DK / "draft01/result/draft.jsonl") == drafts
    assert rows(DK / "draft01/payload/fit.jsonl") == [
        {k: x[k] for k in ("public", "prediction", "id")} for x in fit
    ]
    done = read(DK / "draft01/result/done.json")
    assert (
        done["arm"] == "draft"
        and done["teacher"] == BASE
        and not done["smoke"]
        and done["steps"] == 0
    )
    jobs = read(DK / "review/jobs.json")
    trial = read(DK / "review_retry/jobs.json")
    assert jobs == trial
    topics = {x["display"] - 1: x for x in rows(DK / "review_topics.jsonl")}
    proof = []
    old = rows(DK / "feedback.jsonl")
    for i, (x, y, j, r, o) in enumerate(
        zip(fit, drafts, jobs, reviews, old, strict=True)
    ):
        assert x["id"] == y["id"] == r["id"] == o["id"] and r["i"] == i
        assert y["content"] == tok.decode(y["tokens"], True)
        assert y["prompt"] == tok.prompt(x["public"])
        assert [m["role"] for m in j] == ["system", "user"]
        prefix = (
            x["public"][1]["content"].removesuffix("请直接写教学反馈。")
            + "\n教学稿：\n"
        )
        assert j[1]["content"].startswith(prefix + y["content"] + "\n下面引用的教学稿")
        assert "教师备课（不照抄）" not in str(j)
        assert (r["text"], r["reason"]) == get("review", i)
        kind = qualify(r["text"], y["content"], r["reason"])
        assert (kind == "used") == r["used"] == (i in topics)
        if r["used"]:
            assert validate(r["text"], y["content"]) and topics[i]["text"] == r["text"]
            assert o["teacher"] == review_prompt(x["teacher"], r["text"])
        archive = [
            p
            for sub in ("review", "review_retry")
            if (p := DK / sub / f"{i:03}.json").exists()
        ]
        (answer,) = archive
        ck = read(answer.with_suffix(".claim"))
        assert (
            ck["i"] == i
            and ck["jobs"] == PINS["review/jobs.json"]
            and ck["model"] == "deepseek-v4-flash"
        )
        assert ck["endpoint"].rstrip("/") == "https://myai.bupt.edu.cn/llm-gw/v1"
        proof.append(
            dict(
                i=i,
                id=x["id"],
                draft_tokens=digest(y["tokens"]),
                open_prompt_sha=digest(tok.prompt(j)),
                public_sha=digest(y["prompt"]),
                dk_reply=sha(answer),
                dk_claim=sha(answer.with_suffix(".claim")),
                topic=topics.get(i, {}).get("group"),
                kind=kind,
                accepted=r["used"],
                cap=ck.get("max_tokens"),
                review_text=r["text"],
                review_finish=r["reason"],
                retry=answer.parent.name == "review_retry",
            )
        )
    branches = Counter(v["kind"] for v in proof)
    assert branches == {"used": 74, "retain": 31, "length": 11, "unlocated": 12}
    lines(out / "review_proof.jsonl", proof)
    for f, name in (
        ("draft01/result/draft.jsonl", "draft.jsonl"),
        ("review/jobs.json", "open_jobs.json"),
    ):
        shutil.copyfile(DK / f, out / "payload" / name)
    lines(
        out / "payload/dk_used.jsonl",
        [
            dict(id=v["id"], text=v["review_text"] if v["accepted"] else "")
            for v in proof
        ],
    )
    return dict(
        pins=PINS,
        proof=sha(out / "review_proof.jsonl"),
        by_kind=branches,
        source="draft01",
        open_model="Qwen2.5-7B-Instruct + SFT420",
        open_batch=12,
        open_limit=192,
        open_greedy=True,
        dk_model="deepseek-v4-flash",
        new_api=0,
    )
