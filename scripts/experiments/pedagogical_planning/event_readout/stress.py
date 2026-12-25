"""Replay frozen models, intervene on the same synthetic question and the same item."""

import re
import shutil
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch

from . import features as f
from .learn import Readout
from .refine import decode, multiple, single
from .run import lines, read, sha, source, write


def personal(rows, k):
    groups = defaultdict(list)
    for r in rows:
        groups[r["qid"]].append(r)
    scores = defaultdict(list)
    for v in groups.values():
        if len(v) < 2:
            continue
        assert len({r["body"] for r in v}) == 1
        for r in v:
            own = int(r["diagnosis"][k] == r["gold"])
            other = np.mean(
                [int(t["diagnosis"][k] == r["gold"]) for t in v if r["id"] != t["id"]]
            )
            scores[r["cluster"]].append([own, other, own - other])
    totals = np.stack([np.sum(a, axis=0) for a in scores.values()])
    counts = np.array([len(a) for a in scores.values()])
    ix = np.random.default_rng(42).integers(len(scores), size=(5000, len(scores)))
    dif = totals[ix, 2].sum(1) / counts[ix].sum(1)
    return {
        "n": int(counts.sum()),
        "clusters": len(counts),
        "rates": (totals.sum(0) / counts.sum()).tolist(),
        "ci95": np.quantile(dif, [0.025, 0.975]).tolist(),
    }


def interventions(h, c):
    # Query a uniquely occurring earlier record. Hold text fixed across flip and removal.
    freq = Counter(e["qid"] for e in h + [c])
    index = next(
        i
        for i in range(len(h) - 1, -1, -1)
        if freq[h[i]["qid"]] == 1 and h[i]["date"] < c["date"]
    )
    e = h[index]

    def flip(i):
        alt = h.copy()
        alt[i] = dict(h[i], ok=1 - h[i]["ok"], result=["正确", "错误"][h[i]["ok"]])
        return alt

    q = f"在记录[{e['qid']}]中，学生的作答结果是正确还是错误？"
    yield "present", q, h + [c], e["result"]
    alt = flip(index)
    yield "flip", q, alt + [c], alt[index]["result"]
    yield "absent", q, h[:index] + h[index + 1 :] + [c], "Unknown"
    # Most populated earlier day, excludes current day. The first event is toggled once.
    days = Counter(v["date"].date() for v in h if v["date"].date() < c["date"].date())
    if not days:
        return
    day = days.most_common(1)[0][0]
    q = f"在{day.year}年{day.month}月{day.day}日这一天，学生一共正确回答了多少道题目？请只给出数量。"
    t = next(i for i, v in enumerate(h) if v["date"].date() == day)
    for tag, events in [("count", h), ("count_flip", flip(t))]:
        value = sum(v["ok"] for v in events if v["date"].date() == day)
        yield tag, q, events + [c], str(value)


def probe(h, c, heads, models):
    result = {}
    for tag, q, ev, gold in interventions(h, c):
        mx = torch.from_numpy(f.query(q, ev))
        prob = np.mean([net.memory(mx).sigmoid().numpy() for net in heads], axis=0)
        top = int(prob.argmax())
        many, _full, ix, scoped = multiple(ev, q, prob)
        row = {
            "qs": [q],
            "options": [[single(ev[top], q), many]],
            "selected": [ix],
            "top": [top + 1],
            "scoped": [scoped],
            "absent": [bool(f.ids(q) and ev[top]["qid"] not in f.ids(q))],
        }
        pred = decode(row, models)[0]
        if tag.startswith("count"):
            raw = str(int((prob >= 0.5).sum()))
            ok = (
                re.fullmatch(
                    r"\s*" + re.escape(gold) + r"\s*(?:道|题|次|道题)?[。.\s]*",
                    pred["answer"],
                )
                is not None
            )
        else:
            raw = ev[top]["result"] if prob[top] >= 0.5 else "Unknown"
            ok = pred["answer"] == gold
        result[tag] = {
            "q": q,
            "gold": gold,
            "raw": raw,
            "raw_ok": raw == gold,
            "structured": pred,
            "ok": ok,
        }
    return result


def run(out, p):
    fit = p / "fit01"
    second = p / "refine01"
    files = [fit / f"strict_joint_{seed}.pt" for seed in [42, 137, 2026]]
    models = joblib.load(second / "decode.joblib")
    heads = []
    for file in files:
        net = Readout()
        net.load_state_dict(torch.load(file, weights_only=True))
        heads.append(net.eval())
    write(
        out / "config.json",
        {
            "sources": {
                str(q): sha(q)
                for q in files + [second / "decode.joblib", p / "audit01/paired.jsonl"]
            },
            "api": 0,
            "updates": 0,
            "seed": 42,
            "bootstrap": 5000,
        },
    )
    rows = list(read(p / "audit01/paired.jsonl"))
    vis = []
    with torch.no_grad():
        for r, t in zip(rows, [*source("stage2"), *source("dev_prompts")], strict=True):
            assert r["id"] == t["sample_id"]
            h, c, _qs = f.unpack(t["messages"][1]["content"])
            r["body"] = (c["body"], c["concepts"])
            r["probe"] = probe(h, c, heads, models)
            vis.append(
                {
                    "id": r["id"],
                    "qid": r["qid"],
                    "split": r["split"],
                    "probe": r["probe"],
                }
            )
    lines(out / "interventions.jsonl", vis)
    report = {}
    for split in ["stage2", "dev"]:
        sub = [r for r in rows if r["split"] == split]
        table = {
            k: personal(sub, k)
            for k in [
                "released",
                "prefix_item",
                "prefix_stats",
                "prefix_joint",
                "strict_stats",
                "strict_joint",
                "strict_relative",
            ]
        }
        synthetic = {}
        for name, tags in [
            ("flip", ["present", "flip"]),
            ("presence", ["present", "absent"]),
            ("count", ["count", "count_flip"]),
        ]:
            examples = [r["probe"] for r in sub if all(k in r["probe"] for k in tags)]
            for e in examples:
                assert (
                    e[tags[0]]["q"] == e[tags[1]]["q"]
                    and e[tags[0]]["gold"] != e[tags[1]]["gold"]
                )
            synthetic[name] = {"n": len(examples)}
            for field in ["ok", "raw_ok"]:
                synthetic[name][field] = [
                    sum(e[tag][field] for e in examples) for tag in tags
                ] + [sum(all(e[tag][field] for tag in tags) for e in examples)]
        report[split] = {"personal": table, "synthetic": synthetic}
        print(split, synthetic)
    write(out / "summary.json", report)


if __name__ == "__main__":
    out, p = map(Path, sys.argv[1:])
    out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    shutil.copy2(__file__, out)
    try:
        run(out, p)
        (out / "status").write_text("complete")
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
