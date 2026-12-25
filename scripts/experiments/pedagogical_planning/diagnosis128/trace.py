"""Audit the full pass without treating training-time scores as a held-out result."""

from collections import Counter
import sys, shutil
import numpy as np
from .run import ROOT, b, D
from .control import checked


def audit(out):
    src = ROOT / "plain02"
    checked(src)
    labels = b.LABELS
    starts = b.load(src / "payload/config.json")["trace_labels"]
    inv = {v: k for k, v in starts.items()}
    trace = list(b.rows(src / "result/decision.jsonl"))
    tr = b.load(D / "train.json")
    assert len(trace) == len(tr) == 128
    g = [inv[r["target"]] for r in trace]
    pred = [inv.get(r["top"], "") for r in trace]
    w = [
        r["weights"]["diagnosis"] / r["mask"].count(r["fields"].index("diagnosis"))
        for r in tr
    ]
    z = np.array([r["logits"] for r in trace])
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    v = {}
    for j, l in enumerate(labels):
        idx = np.array(g) == l
        v[l] = dict(
            n=int(idx.sum()),
            weight_per_sample=np.unique(np.array(w)[idx]).tolist(),
            total=float(np.array(w)[idx].sum()),
            first_choice=Counter(np.array(pred)[idx]),
            probability=float(p[idx, j].mean()),
        )
    path = []
    for j in range(0, 128, 16):
        path.append(
            dict(
                step_before=[j // 4, j // 4 + 3],
                seen=Counter(g[j : j + 16]),
                top=Counter(pred[j : j + 16]),
                mean=p[j : j + 16].mean(0).tolist(),
            )
        )
    short = ROOT / "short04/result"
    first = list(b.rows(short / "steps.jsonl"))[0]
    full = next(b.rows(src / "result/steps.jsonl"))
    b.save(
        out / "report.json",
        dict(
            n=128,
            labels=labels,
            by_gold=v,
            top=Counter(pred),
            gold=Counter(g),
            path=path,
            short_vs_full=dict(
                loss=list(b.rows(short / "loss.jsonl"))
                == list(b.rows(src / "result/loss.jsonl"))[:4],
                first_logits=list(b.rows(short / "decision.jsonl")) == trace[:4],
                grad_norm=[first["grad"], full["grad"]],
                signatures=[
                    next(b.rows(d / "snapshots.jsonl"))["signature"]
                    for d in (short, src / "result")
                ],
            ),
        ),
    )


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    audit(out)
    (out / "status").write_text("complete")
