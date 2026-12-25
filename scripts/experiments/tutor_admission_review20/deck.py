"""Prepare a content-blind mapping after E2 verification. Never read its scores."""

import hashlib
import hmac
import json
import re
import secrets
import shutil
from datetime import datetime

from ..tutor_admission20 import BASE, PINS, RAW, TARGET_IDS, TARGET_PUBLIC
from ..tutor_admission20.__main__ import fingerprint, validate
from ..tutor_admission20.panel import ARMS, bind, classify, header, original
from . import ADMIT, ROOT, SRC, digest, dump, lines, read, rows, sha

SPEC = "3d9206e1d84ffc0407b73e18516e3fc96bdaf3f5dcda0943f6822f5370562d7c"
# These are presentation anchors only. No sentiment is computed before lock.
MARKER = re.compile(
    r"\[(?P<strict>\d+)\]|"
    r"[\[【［]\s*(?P<other>\d+)\s*(?:[\]】］]|(?=[^\d\s]|$))|"
    r"(?:第\s*(?P<item>\d+)\s*题|(?:题号|编号)\s*[：:]?\s*(?P<number>\d+))|"
    r"[（(]\s*(?P<maybe>\d+)\s*[）)]"
)
BATCH = 12


def anchors(text):
    return [
        {
            "loc": i,
            "q": str(int(m[m.lastgroup])),
            "start": m.start(),
            "end": m.end(),
            "kind": m.lastgroup,
            "literal": m[0],
        }
        for i, m in enumerate(MARKER.finditer(text), 1)
    ]


def check_spec():
    where = ROOT / "spec01"
    assert sha(where / "frozen.json") == SPEC
    x = read(where / "frozen.json")
    assert x["ids"] == TARGET_IDS and x["public"] == TARGET_PUBLIC
    assert x["e2"] == fingerprint() and x["source"] == PINS[RAW] == sha(RAW)
    assert x["plan"] == sha(where / "PLAN.md") == sha(SRC / "PLAN.md")
    assert x["n"] == 147 and x["responses"] == 441


def public_cards(cases, inputs):
    # Only enough information to substantiate claims. Omit interventions, ids,
    # source groups, target outputs, teacher messages and aggregate metrics.
    needed = {c["id"] for c in cases}
    raw = {
        u["sample_id"]: u["messages"][1]["content"]
        for u in rows(RAW)
        if u["split"] == "train" and u["sample_id"] in needed
    }
    assert set(raw) == needed
    cards = []
    for x, y in zip(cases, inputs, strict=True):
        assert x["id"] == y["id"]
        events, now = original(raw[x["id"]])
        question, body = y["public"][1]["content"].split("\n学情记录\n", 1)
        shown = json.JSONDecoder().raw_decode(body)[0]["可引用历史"]
        assert question == "当前题\n" + now and header(now)["q"] == x["qid"]
        assert header(now)["t"] == x["time"] and len(events) == 199
        assert [header(w) for w in events] == x["events"]
        prior = [w for w in events if header(w)["t"] < x["time"]]
        same = [header(w)["q"] for w in events if header(w)["t"] == x["time"]]
        assert len(prior) + len(same) == 199 and all(w in prior for w in shown)
        status = classify([header(t) for t in shown])
        assert x["qid"] not in status and x["status"] == status
        cards.append(
            {
                "pid": x["i"] + 1,
                "qid": x["qid"],
                "time": x["time"],
                "question": question,
                "visible": shown,
                "status": status,
                "same": same,
                "prior": sorted(prior, key=lambda a: header(a)["t"], reverse=True),
            }
        )
    return cards


def package(job):
    check_spec()
    receipt = read(job / "verified.json")
    assert receipt["tag"] == job.name and receipt["ok"] and not receipt["smoke"]
    assert receipt["code"] == fingerprint() and receipt["stage"] == "probe"
    assert receipt["api"] == receipt["steps"] == 0 and receipt["reload_people"] == 12
    assert receipt["n"] == 147 and receipt["controls"] == 16
    assert receipt["raw"] == sha(job / "result/first.jsonl")
    assert receipt["bind"] == sha(job / "payload/bind.json")
    ret = read(job / "returned.json")
    assert ret["exit"] == 0 and all(
        sha(job / n) == ret["files"][n]
        for n in ("result/first.jsonl", "result/done.json")
    )
    done = read(job / "result/done.json")
    assert done["warm"] == BASE and done["deterministic"] and done["seed"] == 42
    assert done["responses"] == 441 and done["steps"] == done["api"] == 0
    assert done["controls"] == done["repeats"] == 16
    _, cases, pub, jobs, _, _ = bind()
    assert (
        digest(pub) == TARGET_PUBLIC and digest([x["id"] for x in cases]) == TARGET_IDS
    )
    assert rows(job / "cases.jsonl") == cases and rows(job / "public.jsonl") == pub
    assert rows(job / "payload/jobs.jsonl") == jobs
    responses = rows(job / "result/first.jsonl")
    assert validate(cases, jobs, responses, done["stops"]) == 16
    return cases, pub, responses, done["stops"]


def shuffle(cases, responses, salt):
    pool, links = {}, []
    for x, r in zip(cases, responses, strict=True):
        assert (
            x["i"] == r["i"] and r["id"] == x["id"] and list(r["outputs"]) == list(ARMS)
        )
        for arm, v in r["outputs"].items():
            t = v["content"]
            k = (x["i"] + 1, t)
            pool[k] = hmac.new(
                salt, (x["id"] + "\x00" + t).encode(), hashlib.sha256
            ).hexdigest()
            links.append({"pid": k[0], "arm": arm, "tmp": k})
    assert len(set(pool.values())) == len(pool)
    keys = {k: f"{j:03}" for j, k in enumerate(sorted(pool, key=pool.get), 1)}
    blind = [
        {"key": key, "pid": i, "text": t, "anchors": anchors(t)}
        for (i, t), key in keys.items()
    ]
    for link in links:
        link["key"] = keys[link.pop("tmp")]
    return blind, links


def snapshot(path):
    return {
        p.relative_to(path).as_posix(): sha(p)
        for p in path.rglob("*")
        if p.is_file() and p != path / "frozen.json"
    }


def prepare(tag, out):
    job = ADMIT / tag
    cases, pub, responses, _ = package(job)
    cards = public_cards(cases, pub)
    assert len(cards) == 147 and sum(len(c["prior"]) for c in cards) == 29075
    assert (
        sum(len(c["same"]) for c in cards) == 178
        and sum(len(c["visible"]) for c in cards) == 342
    )
    salt = secrets.token_bytes(32)
    blind, links = shuffle(cases, responses, salt)
    assert len(links) == 441 and len(blind) <= 441 - 32
    out.mkdir(exist_ok=False, parents=True)
    private = out / "private"
    private.mkdir()
    (private / "salt").write_bytes(salt)
    lines(private / "links.jsonl", links)
    lines(out / "cards.jsonl", cards)
    lines(out / "blind.jsonl", blind)
    shutil.copy(SRC / "PLAN.md", out)
    for file in SRC.glob("*.py"):
        shutil.copy(file, out)
    meta = {
        "created": datetime.now().astimezone().isoformat(),
        "tag": tag,
        "receipt": sha(job / "verified.json"),
        "raw": sha(job / "result/first.jsonl"),
        "n": 147,
        "paired": 441,
        "unique": len(blind),
        "spec": SPEC,
        "batches": (len(blind) + BATCH - 1) // BATCH,
        "api": 0,
        "steps": 0,
        "files": snapshot(out),
    }
    dump(out / "frozen.json", meta)
    print(
        "digest",
        sha(out / "frozen.json"),
        "articles",
        len(blind),
        "batches",
        meta["batches"],
    )


def inspect(deck, batch):
    d = read(deck / "frozen.json")
    assert 1 <= batch <= d["batches"]
    cards = {w["pid"]: w for w in rows(deck / "cards.jsonl")}
    for z in rows(deck / "blind.jsonl")[(batch - 1) * BATCH : batch * BATCH]:
        x = cards[z["pid"]]
        print(
            z["key"],
            "P" + str(z["pid"]),
            x["question"].split("知识点:")[0].replace("\n", " ")[:110],
        )
        print(z["text"].replace("\n", " "))
        print("号", [(a["loc"], a["literal"]) for a in z["anchors"]])
        found = {a["q"] for a in z["anchors"]}
        routed = x["visible"] + [
            s for s in x["prior"] if header(s)["q"] in found and s not in x["visible"]
        ]
        for old in routed:
            a = header(old)
            print(
                "卡" if old in x["visible"] else "早",
                a["result"],
                a["t"][:10],
                old.split("知识点:")[0].replace("\n", " ")[:126],
            )
        print("同刻号", x["same"])
