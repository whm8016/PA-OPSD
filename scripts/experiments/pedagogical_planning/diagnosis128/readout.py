"""Probe means are conditional on the four label starts. Report off-list maxima separately."""

from collections import Counter
import numpy as np
import sys, shutil, traceback
from .run import ROOT, b, D
from .control import checked
from ..structure128.score import unique, metric


def read(out, tag):
    src = ROOT / tag
    checked(src)
    cfg = b.load(src / "payload/config.json")
    calls = list(b.rows(src / "result/run.jsonl"))
    cases = b.load(src / "samples.json")
    assert calls[0]["config"] == cfg and calls[0]["frozen"] and calls[1]["updates"] == 0
    assert calls[1]["done"] == len(cases)
    trace = list(b.rows(src / "result/trace.jsonl"))
    assert [r["i"] for r in trace] == [r["i"] for r in cases]
    if cfg["short"]:
        test = list(b.rows(src / "result/cache_test.jsonl"))
        assert len(trace) == len(test) == 2 and all(x["max_diff"] <= 0.5 for x in test)
        return dict(cache_ok=True, checks=test, timing=calls[1])
    split = cfg["split"]
    assert [c["key"] for c in cases] == b.load(D / "panel.json")[split]
    dev = split == "dev"
    arm = cfg["arm"]
    gold = {
        v["id"]: v["diagnosis"]
        for v in b.rows(b.LAST / "local_only.jsonl")
        if v["split"] in ("fit", "dev")
    }
    g = [gold[c["key"]] for c in cases]
    actual = None
    if dev:
        gen = {
            "joint": b.ROOT / "official01/result/pred.jsonl",
            "plain": ROOT / "generate02/result/pred.jsonl",
            "prior": ROOT / "prior_dev02/result/pred.jsonl",
            "base": b.ARCH / "base.jsonl",
        }[arm]
        pred = unique(gen)
        actual = [pred[c["key"]]["diagnosis"] for c in cases]
    names = sorted(set.intersection(*(set(r["scores"]) for r in trace)))
    y = np.array([b.LABELS.index(l) for l in g])
    starts = list(cfg["starts"].values())
    assert list(cfg["starts"]) == b.LABELS
    probs = {}
    labels = {}
    summary = {}
    for name in names:
        z = np.array([r["scores"][name]["logits"] for r in trace], float)
        prob = np.exp(z - z.max(1, keepdims=True))
        probs[name] = prob / prob.sum(1, keepdims=True)
        q = labels[name] = z.argmax(1)
        m = metric(g, [b.LABELS[t] for t in q])
        m["outside"] = sum(r["scores"][name]["top"] not in starts for r in trace)
        m["ties"] = int(((z == z.max(1, keepdims=True)).sum(1) > 1).sum())
        by_id = np.argsort(starts)
        alt = by_id[z[:, by_id].argmax(1)]
        m["by_token_id"] = metric(g, [b.LABELS[t] for t in alt])
        m["near_ties"] = int(
            (np.diff(np.sort(z, axis=1)[:, -2:], axis=1) <= 0.25).sum()
        )
        m["correct_margin_over_025"] = int(
            (
                (alt == y)
                & (np.diff(np.sort(z, axis=1)[:, -2:], axis=1).ravel() > 0.25)
            ).sum()
        )
        m["conditional_mean"] = probs[name].mean(0).tolist()
        m["gold_probability"] = float(probs[name][np.arange(len(q)), y].mean())
        summary[name] = m
    paired = {}

    def delta(a, h, mask):
        m = np.array(mask, dtype=bool)
        if not m.any():
            return None
        ca = (labels[a] == y) & m
        ch = (labels[h] == y) & m
        return dict(
            n=int(m.sum()),
            changed=int(((labels[h] != labels[a]) & m).sum()),
            fixes=int((ch & ~ca).sum()),
            breaks=int((ca & ~ch).sum()),
            probability=float((probs[h] - probs[a])[np.arange(len(m)), y][m].mean()),
            by_gold={
                l: dict(
                    n=int((m & (y == i)).sum()),
                    correct_a=int((ca & (y == i)).sum()),
                    correct_h=int((ch & (y == i)).sum()),
                )
                for i, l in enumerate(b.LABELS)
            },
        )

    for a, h in [
        ("own", "gold"),
        ("own", "empty"),
        ("own", "first"),
        ("own", "state"),
        ("swapped", "state"),
        ("own", "math"),
        ("state", "both"),
        ("math", "both"),
        ("both", "verified"),
        ("own", "facts_only"),
        ("wrong_facts", "facts_only"),
        ("generated_reason", "corrected"),
        ("counterfactual", "corrected"),
    ]:
        if h not in names:
            continue
        sub = [
            c["swap_changed"]
            if a in ("swapped", "wrong_facts", "counterfactual")
            else bool(c["verified"])
            if h == "verified"
            else c["valid"]
            if dev
            else True
            for c in cases
        ]
        paired[h + " minus " + a] = dict(
            all=delta(a, h, [True] * len(cases)), changed_or_valid=delta(a, h, sub)
        )
    replay = Counter()
    with (out / "cases.jsonl").open("x", encoding="utf8") as f:
        for i, r in enumerate(trace):
            a = r["scores"].get("replay")
            if a is not None:
                assert actual is not None and actual[i]
                pred = b.LABELS[int(np.argmax(a["logits"]))]
                replay["n"] += 1
                replay["same_official"] += int(pred == actual[i])
                replay["same_official_global"] = replay.get(
                    "same_official_global", 0
                ) + int(a["top"] == cfg["starts"][actual[i]])
                replay["different_from_compact_global"] += int(
                    a["top"] != r["scores"]["own"]["top"]
                )
                replay["same_compact"] += int(pred == b.LABELS[labels["own"][i]])
                replay["outside"] += int(a["top"] not in starts)
            b.line(
                f,
                dict(
                    i=r["i"],
                    q=cases[i]["q"],
                    gold=g[i],
                    valid=cases[i]["valid"],
                    official=actual[i] if actual else None,
                    answers={l: b.LABELS[idx[i]] for l, idx in labels.items()},
                ),
            )
    return dict(
        arm=arm,
        split=split,
        n=len(cases),
        labels=b.LABELS,
        stats=summary,
        paired=paired,
        replay=replay,
        timing=calls[1],
    )


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        ans = read(out, sys.argv[2])
        b.save(out / "verified.json", ans)
        (out / "status").write_text("complete")
        print(ans.get("timing"), ans.get("replay"))
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
