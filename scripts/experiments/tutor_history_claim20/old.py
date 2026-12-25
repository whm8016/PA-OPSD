"""Separate masked audit, restricted to the same 24 preselected IDs."""

import hashlib
import hmac
import json
import re
import secrets
import shutil
import sys
from collections import Counter

from .__main__ import (
    DEV,
    OFFICIAL,
    PINS,
    ROOT,
    SAMPLE,
    SRC,
    TOK,
    O,
    Tokenizer,
    dump,
    join,
    lines,
    lock,
    read,
    ref,
    rows,
    select,
    sha,
    verify,
)

OLD = O / "dk_teacher128_20261220_r1"
ARMS = {"h0": "joint01", "hc": "continue01", "hd": "demo01", "hf": "feedback01"}
CLASSES = {
    "N": "无历史主张",
    "V": "题意可核相符",
    "D": "确切冲突",
    "H": "能定位未说具体方法",
    "U": "无法核实",
}


def deal(d):
    first = ROOT / "deck01"
    f = read(first / "frozen.json")
    assert (
        f["sample"]
        == sha(SAMPLE / "frozen.json")
        == "0dd2111f5b2750b73f6a28bf84dc37c64e8cfd219f3e492181f05ef037950c47"
    )
    assert all(
        sha(SAMPLE / k) == h for k, h in read(SAMPLE / "frozen.json")["files"].items()
    )
    assert all(sha(q) == PINS[q] == f["inputs"][str(q)] for q in [DEV, OFFICIAL, TOK])
    assert sha(first / "cards.jsonl") == f["files"]["cards.jsonl"]
    cards = {z["pid"]: z for z in rows(first / "cards.jsonl")}
    panel = read(SAMPLE / "panel.json")["selected"]
    lookup = {x["id"]: i for i, x in enumerate(panel, 1)}
    assert len(lookup) == len(cards) == 24
    want = set(lookup)
    dev = select(DEV, want)
    off = select(OFFICIAL, want, "_key")
    tok = Tokenizer.from_file(str(TOK))
    for k, i in lookup.items():
        assert cards[i]["question"] == "当前题\n" + off[k]["question_info"]
        assert (
            cards[i]["visible"]
            == json.JSONDecoder().raw_decode(
                dev[k]["public"][1]["content"].split("\n学情记录\n")[1]
            )[0]["可引用历史"]
        )
    d.mkdir(exist_ok=False)
    for p in (
        SRC / "old.py",
        SRC / "__main__.py",
        SRC / "PLAN.md",
        SRC / "OLD_PLAN.md",
        first / "cards.jsonl",
    ):
        shutil.copyfile(p, d / p.name)
    (d / "private").mkdir()
    salt = secrets.token_bytes(32)
    (d / "private/salt").write_bytes(salt)
    links = []
    items = {}
    sources = {}
    for arm, tag in ARMS.items():
        root = OLD / tag
        p = root / "result/responses.jsonl"
        ret = read(root / "returned.json")
        assert ret["exit"] == 0 and sha(p) == ret["files"]["result/responses.jsonl"]
        sources[arm] = [str(p), sha(p)]
        for k, x in select(p, want).items():
            verify(x, dev[k], tok)
            i = lookup[k]
            card = cards[i]
            text = x["content"]
            key = (i, text)
            items[key] = hmac.new(
                salt, (k + "\x00" + text).encode(), hashlib.sha256
            ).hexdigest()
            refs = set(re.findall(r"[\[【]\s*(\d+)\s*[\]】]", text)) - {
                ref(card["question"].split("\n", 1)[1])
            }
            outside = refs - {ref(t) for t in card["visible"]}
            recover = outside & {ref(t) for t in card["prior"]}
            links.append(
                {
                    "pid": i,
                    "arm": arm,
                    "tmp": key,
                    "refs": sorted(refs),
                    "outside": sorted(outside),
                    "recover": sorted(recover),
                    "absent": sorted(outside - recover),
                    "n": len(x["tokens"]),
                    "empty": not text.strip(),
                }
            )
    keys = {z: f"{i:03}" for i, z in enumerate(sorted(items, key=items.get), 1)}
    for x in links:
        x["key"] = keys[x.pop("tmp")]
    lines(d / "private/links.jsonl", links)
    lines(
        d / "blind.jsonl",
        [{"key": n, "pid": i, "text": t} for (i, t), n in keys.items()],
    )
    assert len(links) == 96
    dump(
        d / "frozen.json",
        {
            "sample": f["sample"],
            "arms": sources,
            "people": 24,
            "questions": 21,
            "earlier": [],
            "added": len(keys),
            "api": 0,
            "steps": 0,
            "inputs": f["inputs"],
            "files": {
                p.relative_to(d).as_posix(): sha(p) for p in d.rglob("*") if p.is_file()
            },
        },
    )
    print(len(links), len(keys))


def save(d):
    data = rows(d / "blind.jsonl")
    types = read(d / "types.json")
    assert set(types) == {x["key"] for x in data}
    assert all(v[0] in CLASSES and set(v[1:]) <= set("tsxopga") for v in types.values())
    assert not (d / "sublock.json").exists()
    lock(d)
    flags = {z["key"]: set(z["flags"]) for z in rows(d / "marks.jsonl")}
    for k, v in types.items():
        assert ("x" in v) == (v[0] == "D"), k
        assert (v[0] == "N") == ("N" in flags[k]), k
        # D includes a correctly identified old problem whose result is reversed.
        assert ("s" in v) == (v[0] in {"V", "D"}), k
        assert ("t" in v) <= ("Q" in flags[k] and "x" in v), k
        assert ("x" in v) == bool(set("RW") & flags[k] or "t" in v), k
        assert ("o" in v) <= ("G" in flags[k]), k
    previous = {}
    for p in ("deck01", "deck02", "deck03"):
        prior = ROOT / p
        receipts = read(prior / "lock.json")
        assert all(
            sha(prior / (name + ".jsonl")) == receipts[name]
            for name in ["blind", "marks"]
        )
        f = {}
        for m in rows(prior / "marks.jsonl"):
            f.setdefault(m["key"], set()).update(m["flags"])
        for a in rows(prior / "blind.jsonl"):
            previous[a["pid"], a["text"]] = [p, a["key"], sorted(f[a["key"]])]
    same = {}
    for a in data:
        found = previous.get((a["pid"], a["text"]))
        if found:
            assert found[2] == sorted(flags[a["key"]])
            same[a["key"]] = found
    dump(d / "same.json", same)
    shutil.copyfile(__file__, d / "audit_lock.py")
    dump(
        d / "sublock.json",
        {
            "types": sha(d / "types.json"),
            "lock": sha(d / "lock.json"),
            "deck": sha(d / "frozen.json"),
            "same": sha(d / "same.json"),
            "reader": sha(d / "audit_lock.py"),
        },
    )


def report(d, out):
    sub = read(d / "sublock.json")
    assert all(
        sha(d / p) == sub[k]
        for p, k in [
            ("types.json", "types"),
            ("lock.json", "lock"),
            ("frozen.json", "deck"),
            ("same.json", "same"),
            ("audit_lock.py", "reader"),
        ]
    )
    assert sha(__file__) == sub["reader"]
    types = read(d / "types.json")
    join(d, out)
    data = rows(out / "records.jsonl")
    assert len(data) == 96 and len({z["key"] for z in data}) == len(types)
    tbl = {}
    notes = ["# 旧四组逐条历史断言", ""]
    for x in data:
        x["code"] = types[x["key"]]
        x["bare"] = not bool(re.search(r"[\[【]\s*\d+\s*[\]】]", x["text"]))
    for arm in ARMS:
        q = [z for z in data if z["arm"] == arm]
        tbl[arm] = {
            **read(out / "counts.json")[arm],
            "claims": sum(t["code"][0] != "N" for t in q),
            "evidence": dict(Counter(t["code"][0] for t in q)),
            "no_number": dict(Counter(t["code"][0] for t in q if not t["refs"])),
            "no_brackets": dict(Counter(t["code"][0] for t in q if t["bare"])),
            "only_current_as_past": sum("a" in t["code"] for t in q),
            "bare_claims": sum(t["bare"] and t["code"][0] != "N" for t in q),
            "bare_wrong_result": sum(t["bare"] and "R" in t["flags"] for t in q),
            "hedged": sum("p" in t["code"] for t in q),
            "old_actor": sum("g" in t["code"] for t in q),
            "topic_only": sum("s" in t["code"] and "t" not in t["code"] for t in q),
            "specific": sum("s" in t["code"] for t in q),
            "specific_bare": sum("s" in t["code"] and not t["refs"] for t in q),
            "wrong_topic": sum("t" in t["code"] and "x" in t["code"] for t in q),
            "operation": sum("o" in t["code"] for t in q),
            "operation_matches": sum(
                "o" in t["code"] and t["code"][0] == "V" for t in q
            ),
        }
    for i in range(1, 25):
        notes.extend([f"## P{i:02}", ""])
        for t in data:
            if t["pid"] != i:
                continue
            for z in t["evidence"]:
                notes.append(
                    f"- {t['arm']} · {t['key']} · {CLASSES[t['code'][0]]} · {t['code']} · {z['flags']}　“{z['quote']}”　{z['reason']}"
                )
        notes.append("")
    lines(out / "evidence.jsonl", data)
    dump(out / "summary.json", tbl)
    (out / "逐条依据.md").write_text("\n".join(notes) + "\n", "utf8")
    dump(
        out / "checked.json",
        {
            "api": 0,
            "steps": 0,
            "n": len(data),
            "unique": len(types),
            "sublock": sha(d / "sublock.json"),
            "files": {p.name: sha(p) for p in out.iterdir()},
        },
    )


if __name__ == "__main__":
    mode, name, *args = sys.argv[1:]
    assert __debug__ and all(re.fullmatch("old[a-z0-9_]+", z) for z in [name, *args])
    d = ROOT / name
    if mode == "deal":
        deal(d)
    elif mode == "lock":
        save(d)
    elif mode == "join":
        report(d, ROOT / args[0])
    else:
        raise ValueError(mode)
