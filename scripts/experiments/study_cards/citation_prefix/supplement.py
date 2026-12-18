"""Exploratory card order and Content decompositions. Local archives only."""
import json
import sys
from pathlib import Path
from .effects import ARMS, ALIGN, read, load, fields, sha, write, summarize
from ..harness.cross_scores import stat


def relative(key, history):
    allowed = {key["prefix"] + tail: y for tail, y in key["tails"].items()}
    ordered = [(s.splitlines()[0][1:-1], int(s.endswith("结果: 正确"))) for s in history]
    subset = [(q, label) for q, label in ordered if q in allowed]
    assert len(subset) == len(allowed) and dict(subset) == allowed
    return subset[0][1], subset[-1][1]


def order(p, out):
    cards = read(ALIGN/"panel01/inputs/dev.jsonl")
    a, b = [read(p/f"scores01/{view}.jsonl") for view in ("original", "reverse")]
    assert len(a) == 95
    rows = []
    for u, v, key in zip(a, b, read(p/"tree01/key.jsonl"), strict=True):
        assert u["i"] == v["i"] == key["i"]
        assert u["q"] == v["q"] == key["qid"]
        card = cards[u["i"]-1]
        history = fields(card["public"][1]["content"])[1]["可引用历史"]
        x, y = relative(key, history)
        assert (y, x) == relative(key, history[::-1])
        r = dict(i=u["i"], q=u["q"], first=x, last=y)
        for arm in ARMS:
            o, rev = u[arm]["success"], v[arm]["success"]
            r[arm] = dict(worst=min(o, rev), distance=abs(o-rev))
            if x != y:
                front, back = (o, rev) if x else (rev, o)
                r[arm].update(front=front, back=back, bias=front-back)
        rows.append(r)
    clean = [r for r in rows if r["first"] != r["last"]]
    result = dict(all=summarize(rows, ARMS, ["worst","distance"]),
                  differing=summarize(clean, ARMS, ["front","back","bias"]))
    for name in ARMS:
        from .effects import estimate
        result[name] = estimate([r[name]["bias"] for r in clean], [r["q"] for r in clean])
    result["front_original"] = sum(r["first"] for r in clean)
    write(out/"paired.jsonl", rows)
    return result


def split(p, out):
    panel = {r["i"]:r for r in read(p/"mathstats01/pairs.jsonl")}
    scores = read(p/"model_stats01/paired.jsonl")
    meta = read(p/"generated01/by_student.jsonl")
    assert len(meta) == 140 and len(panel) == 36
    masks = {k:[] for k in ("gain","loss","unchanged","same_ids","other_ids","E_P","P_E","other_math")}
    for r, s in zip(meta, scores, strict=True):
        assert (r["id"],r["q"],r["i"]) == (s["id"],s["qid"],s["i"])
        before, after = (r[k] for k in ARMS)
        masks[{1:"gain",0:"unchanged",-1:"loss"}[after["only"]-before["only"]]].append(s)
        masks["same_ids" if before["cited"] == after["cited"] else "other_ids"].append(s)
        if r["i"] in panel:
            z = panel[r["i"]]
            assert z["q"] == s["qid"]
            label = "_".join(z[k]["label"] for k in ARMS)
            masks[label if label in ("E_P","P_E") else "other_math"].append(s)
    result = {}
    for name, group in masks.items():
        result[name] = dict(ids=[s["i"] for s in group], stats=stat(group,{"evidence":1,"teacher":-1}))
    for keys in (("gain","loss","unchanged"),("same_ids","other_ids")):
        assert sorted(i for k in keys for i in result[k]["ids"]) == list(range(1,141))
    return result


if __name__ == "__main__":
    mode, p, dest = sys.argv[1:]
    out = Path(dest)
    out.mkdir()
    report = {"order":order, "split":split}[mode](Path(p), out)
    report.update(code=sha(Path(__file__)), note=sha(Path(p)/"顺序补充.md"))
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False),"utf8")
    print(mode, "ok")
