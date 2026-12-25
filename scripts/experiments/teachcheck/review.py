"""Offline consistency checks. No requests and no score edits."""
from . import R, rows, read, dump, sha
from .train import paths
from ..equal420.score import DIMENSIONS
from collections import Counter
import math
import sys
import numpy as np


def run(tag, dest):
    dest.mkdir()
    _, full = paths("train01")
    p = R / tag
    data, summary = rows(p/"paired.jsonl"), read(p/"summary.json")
    panel = rows(R/"panel01/dev.jsonl")
    verify = read(R/"train01/full.json")
    assert len(data) == 140 and [x["id"] for x in panel] == [x["id"] for x in data]
    assert len(set(x["qid"] for x in data)) == 92
    assert verify["first_batch_equal"] and verify["smoke_reproduced"]
    seen, metrics, audit = set(), {}, {}
    for a, job in full.items():
        j = verify["jobs"][a]
        path = job/"result"
        info = read(path/"done.json")
        norms = [s["frobenius"] for s in info["norms"].values()]
        assert len(norms) == 196 and min(norms) > 0 and info["initial"] != info["final"]
        steps = rows(path/"steps.jsonl")
        assert len(steps) == 32 and all(x["grad"]>0 and x["updated"] and x["lr"]==5e-5 for x in steps)
        trace = rows(path/"rollouts.jsonl")
        assert len(trace) == 128 and all(x["input_shift_verified"] for x in trace)
        ce = sum(sum(v>0 for v in x["ce_gradient"]) for x in trace)
        kl = sum(len(x["kl_gradient"]) for x in trace)
        assert ce == j["ce_tokens"] == 20067 and kl == j["kl_tokens"]
        assert j["teacher_unchanged"] and j["reloaded"] and not j["empty"]
        prv = []
        for d, g in zip(data, rows(path/"responses.jsonl"), strict=True):
            ev = d[a]
            assert d["id"] == g["id"] and g["content"] == ev["content"]
            raw = ev["raw"]
            assert raw["scores"] and raw["key"]
            seen.add(raw["slot"])
            rec = [raw["scores"][k] for k in DIMENSIONS]
            assert all(1<=s<=5 for s in rec) and sum(rec)/4 == ev["score"]
            prv.append(rec)
        metrics[a] = np.asarray(prv)
        spec = summary["arms"][a]
        assert spec["valid"] == 140 and abs(metrics[a].mean()-spec["observed"])<1e-10
        audit[a] = dict(ce_nonzero=ce, kl_positions=kl, min_grad=min(x["grad"] for x in steps),
                        first_kl_grad_max=max((v for x in trace[:4] for v in x["kl_gradient"]),default=None),
                        delta_frobenius=math.sqrt(sum(s*s for s in norms)), modules=len(norms),
                        final=info["final"], content=float(metrics[a].mean()), steps=len(steps),
                        responses_sha=sha(path/"responses.jsonl"))
    components = {}
    for pair, vals in summary["pairs"].items():
        a,b = pair
        d = metrics[a]-metrics[b]
        s = d.mean(1)
        assert vals["win"] == (s>0).sum() and vals["loss"] == (s<0).sum()
        assert vals["tie"] == (s==0).sum() and abs(s.mean()-vals["observed"]) < 1e-10
        components[pair] = dict(zip(DIMENSIONS, d.mean(0).tolist()))
    usage = Counter(summary["usage"])
    requests = summary["requests"]
    for k in ("blind01", "blind02"):
        br = read(R/k/"summary.json")
        requests += br["requests"]
        usage.update(br["usage"])
    assert len(seen)==len(rows(p/"order.jsonl"))
    assert requests == len(list(R.glob("*/calls/*.claim"))) <= 1000
    report = dict(arms=audit, dimensions=components, unique=len(seen), n=560,
                  ledger_claims=requests, usage_reported=dict(usage),
                  score_sha=sha(p/"summary.json"), paired_sha=sha(p/"paired.jsonl"),
                  official=summary["config"], new_api=0)
    dump(dest/"audit.json",report)
    print(requests,usage,components)


if __name__ == "__main__":
    run(sys.argv[1],R/sys.argv[2])
