"""Mask all paired responses on the 116-person complement before reading."""

import hashlib
import hmac
import json
import re
import secrets
import shutil
import sys
from datetime import datetime

from .__main__ import (
    DEV,
    OFFICIAL,
    PINS,
    ROOT,
    SAMPLE,
    SRC,
    TOK,
    Tokenizer,
    dump,
    lines,
    read,
    ref,
    rows,
    select,
    sha,
    stamp,
    verify,
)
from .old import OLD

ARMS = {"hc": "continue01", "hd": "demo01"}
PIN = {
    "hc": "faece28101db8f5457d760d2ee64415a64a11400b68541d989d547ee63981384",
    "hd": "e1910ca06646fc231571fe008049d3f7c38a37b9dd76e3bc607d653e12da3cd6",
}


def prepare(path):
    assert (
        sha(SAMPLE / "frozen.json")
        == "0dd2111f5b2750b73f6a28bf84dc37c64e8cfd219f3e492181f05ef037950c47"
    )
    assert all(
        sha(SAMPLE / k) == h for k, h in read(SAMPLE / "frozen.json")["files"].items()
    )
    assert all(sha(p) == PINS[p] for p in (DEV, OFFICIAL, TOK))
    chosen = read(SAMPLE / "panel.json")["selected"]
    used = {x["id"] for x in chosen}
    dev = {x["id"]: x for x in rows(DEV) if x["id"] not in used}
    assert (
        len(used) == 24
        and len(dev) == 116
        and len({k.split("||")[0] for k in set(dev) | used}) == 140
    )
    raw = select(OFFICIAL, set(dev), "_key")
    tok = Tokenizer.from_file(str(TOK))
    cards = []
    mapping = {}
    for pid, (k, x) in enumerate(dev.items(), 1):
        head, payload = x["public"][1]["content"].split("\n学情记录\n")
        assert head == "当前题\n" + raw[k]["question_info"]
        q = ref(raw[k]["question_info"])
        now = stamp(head)
        old = raw[k]["history_info"]
        assert len(old) == 199 and all(stamp(w) <= now for w in old)
        prior = sorted([w for w in old if stamp(w) < now], key=stamp, reverse=True)
        shown = json.JSONDecoder().raw_decode(payload)[0]["可引用历史"]
        assert all(w in prior and ref(w) != q for w in shown)
        assert all(w.rsplit("结果: ", 1)[1] in ("正确", "错误") for w in prior)
        cards.append(
            {
                "pid": pid,
                "qid": q,
                "question": head,
                "visible": shown,
                "prior": prior,
                "same": [ref(w) for w in old if stamp(w) == now],
            }
        )
        mapping[k] = pid
    assert (
        len({q["qid"] for q in cards}) == 76
        and sum("image_" in q["question"] for q in cards) == 54
    )
    path.mkdir(exist_ok=False)
    private = path / "private"
    private.mkdir()
    for p in (SRC / "HOLD_PLAN.md", SRC / "hold_deal.py"):
        shutil.copy(p, path)
    lines(path / "cards.jsonl", cards)
    lines(
        path / "people.jsonl",
        [
            {"pid": mapping[k], "qid": cards[mapping[k] - 1]["qid"], "id": k}
            for k in dev
        ],
    )
    dump(
        path / "panel.json",
        {
            "time": datetime.now().isoformat(),
            "original": sha(SAMPLE / "frozen.json"),
            "people": sha(path / "people.jsonl"),
            "cards": sha(path / "cards.jsonl"),
            "plan": sha(path / "HOLD_PLAN.md"),
            "count": 116,
            "questions": 76,
            "prior": sum(len(x["prior"]) for x in cards),
            "same": sum(len(x["same"]) for x in cards),
            "visible": sum(len(x["visible"]) for x in cards),
            "overlap_qid": len({x["q"] for x in chosen} & {c["qid"] for c in cards}),
        },
    )
    secret = secrets.token_bytes(32)
    (private / "salt").write_bytes(secret)
    pool = {}
    links = []
    for arm, tag in ARMS.items():
        d = OLD / tag
        p = d / "result/responses.jsonl"
        ret = read(d / "returned.json")
        assert (
            ret["exit"] == 0
            and sha(p) == ret["files"]["result/responses.jsonl"] == PIN[arm]
        )
        for k, z in select(p, set(dev)).items():
            verify(z, dev[k], tok)
            body = z["content"]
            key = (mapping[k], body)
            pool[key] = hmac.new(
                secret, (k + "\x00" + body).encode(), hashlib.sha256
            ).hexdigest()
            links.append(
                {
                    "pid": mapping[k],
                    "arm": arm,
                    "tmp": key,
                    "n": len(z["tokens"]),
                    "empty": not body.strip(),
                    "capped": len(z["tokens"]) == 192
                    and z["tokens"][-1] not in {151643, 151645},
                }
            )
    assert len(links) == 232 and len(pool) == len(set(pool.values()))
    numbered = {z: f"{i:03}" for i, z in enumerate(sorted(pool, key=pool.get), 1)}
    for z in links:
        z["key"] = numbered[z.pop("tmp")]
    lines(private / "links.jsonl", links)
    lines(
        path / "blind.jsonl",
        [{"key": q, "pid": i, "text": t} for (i, t), q in numbered.items()],
    )
    dump(
        path / "frozen.json",
        {
            "time": datetime.now().isoformat(),
            "steps": 0,
            "api": 0,
            "people": 116,
            "articles": len(numbered),
            "paired": 232,
            "source": PIN,
            "files": {
                p.relative_to(path).as_posix(): sha(p)
                for p in path.rglob("*")
                if p.is_file()
            },
        },
    )
    print(read(path / "panel.json"), len(numbered), sha(path / "frozen.json"))


if __name__ == "__main__":
    assert (
        __debug__
        and len(sys.argv) == 2
        and re.fullmatch("holddeck[a-z0-9_]+", sys.argv[1])
    )
    prepare(ROOT / sys.argv[1])
