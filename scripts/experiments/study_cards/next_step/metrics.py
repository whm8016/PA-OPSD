"""Unprivileged free-response checks, and pre-specified paired directional readouts."""

import json
import re
import sys
from pathlib import Path

import numpy as np

from ..lesson_rank.pack import OLD, extract, fields, load, read, sha, write
from ..math_content.blind import PACK
from .review import ARMS, stat


def features(reply, q, good, bad):
    text = reply["content"]
    refs = set(re.findall(r"\[(\d+)\]", text)) - {q}
    return {
        "refs": sorted(refs),
        "backed": bool(refs) and refs <= good,
        "wrong": bool(refs & bad),
        "external": bool(refs - good - bad),
        "absent": not refs,
        "cap": len(reply["tokens"]) == 192,
        "empty": not text.strip(),
        "size": len(reply["tokens"]),
    }


def dev(root):
    base = OLD / "uniform"
    m = root / "math"
    files = []
    for d in [base, m]:
        v = load(d / "verified.json")
        path = d / "generate/responses.jsonl"
        assert sha(path) == v["sha256"] and v["dev"] == 140 and v["updates"] == 105
        files.append(path)
    pub = read(PACK / "public.jsonl")
    assert sha(PACK / "public.jsonl") == load(PACK / "manifest.json")["dev"]
    allrows = []
    for i, (u, x, y) in enumerate(
        zip(pub, read(files[0]), read(files[1]), strict=True), 1
    ):
        assert (
            x["id"] == y["id"] == u["id"]
            and x["prediction"] == y["prediction"]
            and x["prompt"] == y["prompt"]
        )
        q = extract(u["public"])[0]
        old = fields(u["public"][1]["content"])[1]["可引用历史"]
        good = {t.splitlines()[0][1:-1] for t in old if t.endswith("结果: 正确")} - {q}
        bad = (
            {t.splitlines()[0][1:-1] for t in old if t.endswith("结果: 错误")}
            - {q}
            - good
        )
        allrows.append(
            {
                "i": i,
                "q": q,
                "same": x["content"] == y["content"],
                "mixed": bool(good and bad),
                "uniform": features(x, q, good, bad),
                "math": features(y, q, good, bad),
            }
        )
    ds = load(m / "audit.json")["diagnosis"]
    assert (
        ds["n"] == 140 and ds["correct"] == 111 and len({r["q"] for r in allrows}) == 92
    )
    info = {
        "diagnosis": ds,
        "source": {str(f): sha(f) for f in files},
        "same": sum(r["same"] for r in allrows),
    }
    for name, rows in [("all", allrows), ("mixed", [r for r in allrows if r["mixed"]])]:
        rec = info[name] = {}
        for cat in ["backed", "wrong", "external", "absent", "cap", "empty"]:
            x = {a: np.array([int(r[a][cat]) for r in rows]) for a in ARMS}
            rec[cat] = {
                "counts": {a: int(v.sum()) for a, v in x.items()},
                "delta": stat(x["math"] - x["uniform"], [r["q"] for r in rows]),
            }
        rec["length"] = {a: float(np.mean([r[a]["size"] for r in rows])) for a in ARMS}
        print(name, {k: d.get("counts", d) for k, d in rec.items()})
    return info, allrows


def directions(root):
    folder = root / "direction_full"
    f = folder / "measurements.jsonl"
    assert sha(f) == load(folder / "verified.json")["sha"]
    assert all(
        sha(Path(k)) == v
        for k, v in load(root / "direction01/binding.json")["checks"].items()
    )
    g = read(root / "direction01/key.jsonl")
    data = read(f)
    assert len(g) == 256 and len(data) == 512
    lookup = {(r["arm"], r["index"]): r["values"] for r in data}
    result = {"source": sha(f)}
    records = []
    for channel, name in enumerate(["symbol", "word"]):
        pairs = []
        for i in range(0, len(g), 2):
            x, y = g[i : i + 2]
            assert (
                x["side"] == 0
                and y["side"] == 1
                and all(x[k] == y[k] for k in ["q", "name", "a", "b"])
            )
            rec = {"q": x["name"], "index": i, "form": name}
            for arm in ARMS:
                a, b = [lookup[arm, j][channel] for j in [i, i + 1]]
                v, w = [r["logits"][0] - r["logits"][1] for r in [a, b]]
                prob = float(np.exp(a["logp"]).sum() + np.exp(b["logp"]).sum()) / 2
                assert 0 <= prob <= 1.00001
                rec[arm] = {
                    "both": int(v > 0 and w < 0),
                    "positive": int(v > 0),
                    "negative": int(w < 0),
                    "margin": (v - w) / 2,
                    "ordered": int(v > w),
                    "tie": int(v == 0 or w == 0),
                    "mass": prob,
                    "rank1": (int(a["ranks"][0] == 1) + int(b["ranks"][1] == 1)) / 2,
                }
            pairs.append(rec)
        records += pairs
        d = result[name] = {}
        for k in pairs[0]["uniform"]:
            vals = {a: np.array([r[a][k] for r in pairs]) for a in ARMS}
            diff = vals["math"] - vals["uniform"]
            d[k] = {"mean": {a: float(v.mean()) for a, v in vals.items()}}
            if k in ["both", "positive", "negative", "ordered", "tie"]:
                d[k]["stat"] = stat(diff, [r["q"] for r in pairs])
            else:
                draw = np.random.default_rng(42).multinomial(
                    16, [1 / 16] * 16, size=10000
                )
                delta = np.array([diff[i::16].mean() for i in range(16)])
                d[k]["stat"] = {
                    "mean": float(diff.mean()),
                    "ci": np.quantile(draw @ delta / 16, [0.025, 0.975]).tolist(),
                }
        d["families"] = {
            q: {a: sum(r[a]["both"] for r in pairs if r["q"] == q) for a in ARMS}
            for q in sorted({r["q"] for r in pairs})
        }
        print(name, d["both"], d["margin"])
    return result, records


def run(cmd, root, out):
    assert __debug__ and cmd in ("dev", "directions")
    out.mkdir()
    obj, rows = (dev if cmd == "dev" else directions)(root)
    write(out / "rows.jsonl", rows)
    obj["entry"] = sha(Path(__file__))
    (out / "summary.json").write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), "utf8"
    )


if __name__ == "__main__":
    run(sys.argv[1], *map(Path, sys.argv[2:4]))
