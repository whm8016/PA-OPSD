"""Offline separability of the four candidate scores, without fitting any offsets."""

import sys, shutil
import numpy as np
from .run import ROOT, b
from .control import checked


def auc(v, a):
    diff = v[a][:, None] - v[~a][None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def calc(folder, tag):
    checked(folder)
    traces = list(b.rows(folder / "result/trace.jsonl"))
    samples = b.load(folder / "samples.json")
    local = {
        r["i"]: r
        for r in b.rows(b.LAST / "local_only.jsonl")
        if r["split"] in ("fit", "dev")
    }
    assert [x["i"] for x in traces] == [r["i"] for r in samples]
    assert [local[x["i"]]["id"] for x in traces] == [r["key"] for r in samples]
    gold = np.array([b.LABELS.index(local[t["i"]]["diagnosis"]) for t in traces])
    qs = np.array([v["q"] for v in samples])
    names = sorted(set.intersection(*(set(r["scores"]) for r in traces)))
    byid = np.array(
        list(b.load(folder / "payload/config.json")["starts"].values())
    ).argsort()
    out = {}
    ranks = {}
    for name in names:
        z = np.array([r["scores"][name]["logits"] for r in traces])
        exp = np.exp(z - z.max(1, keepdims=True))
        prob = exp / exp.sum(1, keepdims=True)
        pred = byid[z[:, byid].argmax(1)]
        ranks[name] = pred
        subset = gold >= 2
        diff = z[:, 3] - z[:, 2]
        same = (
            (qs[:, None] == qs[None, :]) & (gold[:, None] == 3) & (gold[None, :] == 2)
        )
        margins = (diff[:, None] - diff[None, :])[same]
        out[name] = dict(
            per_class={
                lab: dict(
                    n=int((gold == j).sum()),
                    auc=auc(prob[:, j], gold == j),
                    gold_mean=float(prob[gold == j, j].mean()),
                    other_mean=float(prob[gold != j, j].mean()),
                    hits=int(((gold == j) & (pred == j)).sum()),
                    pred=int((pred == j).sum()),
                )
                for j, lab in enumerate(b.LABELS)
            },
            transfer_vs_procedural_auc=auc(diff[subset], gold[subset] == 3),
            transfer_vs_procedural_same=dict(
                n=len(margins),
                wins=int((margins > 0).sum()),
                ties=int((margins == 0).sum()),
            ),
            transfer_margin_by_class=[float(diff[gold == j].mean()) for j in (2, 3)],
        )
    pair = {}
    for a, h in [
        ("own", "gold"),
        ("swapped", "state"),
        ("state", "both"),
        ("both", "verified"),
    ]:
        if h in names:
            f, t = ranks[a], ranks[h]
            pair[h + " minus " + a] = dict(
                changed=int((f != t).sum()),
                fixes=int(((f != gold) & (t == gold)).sum()),
                breaks=int(((f == gold) & (t != gold)).sum()),
            )
    return dict(source=tag, n=len(samples), by_token_id=pair, measures=out)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    for tag in sys.argv[2:]:
        x = calc(ROOT / tag, tag)
        b.save(out / (tag + ".json"), x)
        print(tag, x["by_token_id"])
        for k, v in x["measures"].items():
            print(
                k,
                round(v["transfer_vs_procedural_auc"], 3),
                v["transfer_vs_procedural_same"],
                [round(z["auc"], 3) for z in v["per_class"].values()],
            )
    (out / "status").write_text("complete")
