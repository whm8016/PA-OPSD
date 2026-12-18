"""Create blinded lists, then link frozen annotations. Neither mode contacts any grader."""

import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..next_step.review import stat
from ..lesson_rank.pack import OLD, ROOT, extract, load, read, sha, write
from ..math_content.blind import PACK

M = ROOT / "math_content_20261216_r1"
ARMS = ["teacher","evidence"]


def dev(root):
    panel = M / "panel01/responses.jsonl"
    assert sha(panel) == load(M / "stats01/summary.json")["input"]
    old = {x["i"]: x for x in read(panel) if x["arm"] == "uniform"}
    assert len(old) == 36
    public = read(PACK / "public.jsonl")
    for arm, d in zip(ARMS,[root/k for k in ARMS],strict=True):
        f = d / "generate/responses.jsonl"
        assert sha(f) == load(d / "verified.json")["sha256"]
        for i, (z, u) in enumerate(zip(read(f), public, strict=True), 1):
            if i not in old:
                continue
            assert old[i]["id"] == u["id"] == z["id"]
            q = extract(u["public"])[0]
            assert q == old[i]["qid"]

            yield (
                {"arm": arm, "i": i, "qid": q, "cap": len(z["tokens"]) == 192},
                {
                    "q": q,
                    "question": u["public"][1]["content"]
                    .split("知识点:")[0]
                    .split("\n", 2)[2],
                    "reply": z["content"],
                },
            )


def blind(root, kind, out):
    assert __debug__
    pairs = list(dev(root))
    assert len(pairs) == (72 if kind == "dev" else 64)
    random.Random(42 if kind == "dev" else 314).shuffle(pairs)
    out.mkdir()
    write(out / "key.jsonl", [dict(**k, code=i) for i, (k, t) in enumerate(pairs, 1)])
    write(out / "read.jsonl", [dict(**t, code=i) for i, (k, t) in enumerate(pairs, 1)])
    (out / "meta.json").write_text(
        json.dumps(
            {
                "kind": kind,
                "files": {
                    str(p): sha(p)
                    for p in (
                        root / "实跑约定.md",
                        root.parent / "next_step_20261216_r1/数学复核.md",
                        *(root/n/"generate/responses.jsonl" for n in ARMS),
                        out / "key.jsonl",
                        out / "read.jsonl",
                        Path(__file__),
                    )
                },
            },
            indent=2,
        ),
        "utf8",
    )
    print(kind, len(pairs))


def compare(src, out):
    assert __debug__
    m = load(src / "meta.json")
    for f, h in m["files"].items():
        assert sha(Path(f)) == h
    f = src / "labels.tsv"
    assert sha(f) == (src / "labels.sha").read_text("ascii").strip()
    labels = [l.split("\t") for l in f.read_text("utf8").splitlines()]
    pairs = {}
    labels_by_text = {}
    for k, t, (idx, flag, why) in zip(
        read(src / "key.jsonl"), read(src / "read.jsonl"), labels, strict=True
    ):
        assert str(k["code"]) == str(t["code"]) == idx and k["qid"] == t["q"] and why
        assert flag in ("E", "P", "U", "E!", "P!", "U!")
        assert labels_by_text.setdefault((t["q"],t["reply"]),flag)==flag
        r = pairs.setdefault(k["i"], {"i": k["i"], "q": k["qid"]})
        assert k["arm"] not in r and r["q"] == k["qid"]
        r[k["arm"]] = {
            "code": k["code"],
            "label": flag[0],
            "leak": "!" in flag,
            "cap": k["cap"],
            "reason": why,
        }
    rows = [pairs[i] for i in sorted(pairs)]
    assert all(set(r) == {"i", "q", *ARMS} for r in rows)
    out.mkdir()
    write(out / "pairs.jsonl", rows)
    obj = {
        "kind": m["kind"],
        "labels": sha(f),
        "code": sha(Path(__file__)),
        "views": {},
    }
    views = {
        "all": rows,
        "below_cap": [r for r in rows if not any(r[a]["cap"] for a in ARMS)],
    }
    views["without3816"]=[r for r in rows if r["q"]!="3816"]
    for name, part in views.items():
        if not part:
            continue
        rec = obj["views"][name] = {}
        for cat in ["P", "E", "U", "leak", "cap"]:
            z = {
                a: np.array(
                    [
                        int(
                            r[a][cat]
                            if cat in ("cap", "leak")
                            else r[a]["label"] == cat
                        )
                        for r in part
                    ]
                )
                for a in ARMS
            }
            rec[cat] = {
                "counts": {a: int(v.sum()) for a, v in z.items()},
                "delta": stat(z["evidence"] - z["teacher"], [r["q"] for r in part]),
            }
    (out / "summary.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False), "utf8"
    )
    for k, v in obj["views"]["all"].items():
        print(k, v)


if __name__ == "__main__":
    cmd, src, out = sys.argv[1:]
    if cmd == "compare":
        compare(Path(src), Path(out))
    else:
        assert cmd=="dev"
        blind(Path(src), cmd, Path(out))
