"""Recreate the cohort by direct scans, then compare rankings by pair counting."""
import json
import shutil
import sys
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from pilot import ARMS, ROOT, SRC, dump, save


def read(f):
    return [json.loads(s) for s in f.read_text("utf8").splitlines()]


def check(src, out):
    inv = SRC/"inventory01"
    history = defaultdict(list)
    for r in read(inv/"events.jsonl"):
        history[r["u"]].append(r)
    item = {r["q"]:r for r in read(inv/"items.jsonl")}
    y = {r["i"]:r["y"] for r in read(inv/"labels.jsonl")}
    pred = read(SRC/"budget01/predictions.jsonl")
    ref = {}
    for r in sorted(pred,key=lambda e:(e["t"],int(e["q"]),e["i"])):
        if not y[r["i"]]:
            ref.setdefault((r["u"],item[r["q"]]["tags"][-1]),r)
    data = read(src/"samples.jsonl")
    assert len(ref)==len(data)==len({(a["u"],a["tag"]) for a in data})
    users = defaultdict(list)
    for a in data:
        u,k = a["u"],a["tag"]
        anchor = ref[u,k]
        assert anchor["i"]==a["i"] and all(a["risk"][m]==1-anchor["p"][m] for m in ARMS)
        candidates = []
        first_time = {}
        for b in history[u]:
            z = item[b["q"]]
            first_time.setdefault(z["cluster"],b["t"])
            if b["t"]>anchor["t"] and z["tags"][-1]==k and first_time[z["cluster"]]==b["t"]:
                if not candidates or candidates[0]["t"]==b["t"]:
                    candidates.append(b)
        if not candidates:
            assert "next_i" not in a
            continue
        # Re-check ties against only strictly earlier timestamps.
        t = candidates[0]["t"]
        known = {item[r["q"]]["cluster"] for r in history[u] if r["t"]<t}
        b = min((r for r in history[u] if r["t"]==t and item[r["q"]]["cluster"] not in known
                 and item[r["q"]]["tags"][-1]==k),key=lambda r:(int(r["q"]),r["i"]))
        assert b["i"]==a["next_i"] and y[b["i"]]==1-a["missed"]
        users[u].append(a)
    stats = []
    for u,g in users.items():
        pos,neg = ([[a["risk"][m] for m in ARMS] for a in g if a["missed"]==v] for v in (1,0))
        if pos and neg:
            delta = np.array(pos)[:,None,:]-np.array(neg)[None,:,:]
            stats.append(dict(u=u,pairs=len(pos)*len(neg),auc=((delta>0)+.5*(delta==0)).mean((0,1)).tolist()))
    dump(out/"samples.jsonl",stats)
    scores = np.array([a["auc"] for a in stats])
    old = json.loads((src/"metrics.json").read_text("utf8"))["any_later"]
    assert np.allclose(scores.mean(0),[old["within_user_auc"][m] for m in ARMS],atol=1e-12,rtol=0)
    boot = np.random.default_rng(1218).integers(0,len(stats),(10000,len(stats)))
    mat = np.column_stack((scores, scores[:,2]-scores[:,1], scores[:,1]-scores[:,0]))
    lo,hi = np.quantile(mat[boot].mean(1),[.025,.975],axis=0)
    results = dict(anchors=len(data), people=len(stats), pairs=sum(r["pairs"] for r in stats),
                   auc={m:[v,l,h] for m,v,l,h in zip((*ARMS,"L-Tot","Tot-P2"),mat.mean(0),lo,hi)})
    save(out/"metrics.json",results)
    print(results)


if __name__=="__main__":
    parent,name = sys.argv[1:]
    assert name.isidentifier() and parent.isidentifier()
    base = ROOT/"error_followup_20261218_r1"
    out = base/name
    out.mkdir(exist_ok=False)
    shutil.copyfile(__file__,out/"verify.py")
    save(out/"config.json",dict(parent=parent,seed=1218,replicates=10000))
    save(out/"status.json",dict(status="running"))
    try:
        check(base/parent,out)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("Rebuilt cohort. Pair counts match.\n",encoding="utf8")
    save(out/"status.json",dict(status="done"))
