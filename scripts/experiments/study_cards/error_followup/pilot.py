"""Read only frozen, out-of-fold training-pool forecasts. No parameter updates."""
import hashlib
import json
import shutil
import sys
import traceback
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[4] / "outputs/pa_opsd"
SRC = ROOT / "step_state_20261218_r1"
ARMS = ("P2", "Tot", "L")


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def dump(path, seq):
    with path.open("w", encoding="utf8") as f:
        for row in seq:
            print(json.dumps(row, ensure_ascii=False), file=f)


def pairs(history, items, labels, pred, log):
    # Lock eligibility before looking at the follow-up outcome.
    seen, started, pending = set(), set(), {}
    for t, same in groupby(history, lambda x: x["t"]):
        batch = sorted(same, key=lambda x: (int(x["q"]), x["i"]))
        for r in batch:
            q = items[r["q"]]
            k = q["tags"][-1]
            if k in pending and r["first"] and q["cluster"] not in seen:
                a = pending.pop(k)
                delay = (datetime.fromisoformat(t)-datetime.fromisoformat(a["t"])).total_seconds()
                assert delay > 0 and a["u"] == r["u"] and a["cluster"] != q["cluster"]
                a.update(next_i=r["i"], next_q=r["q"], next_t=t, next_cluster=q["cluster"],
                         hours=delay/3600, missed=1-labels[r["i"]])
        for r in batch:
            i = r["i"]
            q = items[r["q"]]
            k = q["tags"][-1]
            seen.add(q["cluster"])
            if i not in pred or labels[i] or k in started:
                continue
            started.add(k)
            a = dict(i=i, u=r["u"], q=r["q"], cluster=q["cluster"], t=t, tag=k,
                     risk={m:1-pred[i]["p"][m] for m in ARMS})
            log[k] = pending[k] = a


def score(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["u"]].append(r)
    def auc(g, arm):
        return float(roc_auc_score([r["missed"] for r in g], [r["risk"][arm] for r in g]))
    both = [g for g in by.values() if len({r["missed"] for r in g}) == 2]
    return dict(n=len(rows), users=len(by), misses=sum(r["missed"] for r in rows),
                pooled_auc={m:auc(rows,m) for m in ARMS} if len({r["missed"] for r in rows})==2 else {},
                users_with_both=len(both),
                within_user_auc={m:float(np.mean([auc(g,m) for g in both])) for m in ARMS} if both else {})


def run(out):
    files = ["inventory01/"+s+".jsonl" for s in ("events","items","labels","samples")]
    files += ["budget01/predictions.jsonl", "budget01/samples.jsonl"]
    paths = [SRC/f for f in files]
    save(out/"config.json", dict(inputs={f:hashlib.sha256(p.read_bytes()).hexdigest()
        for f,p in zip(files,paths)}, arms=ARMS, seed=None, new_training=False, api=0))
    events, bank, ys, users, preds, splits = [[json.loads(s) for s in p.read_text("utf8").splitlines()] for p in paths]
    items = {r["q"]:r for r in bank}
    labels = {r["i"]:r["y"] for r in ys}
    pred = {r["i"]:r for r in preds}
    assert len(users)==420 and len(events)==len(labels)==83580 and len(pred)==len(preds)==49096
    folds = {r["u"]:r["user_fold"] for r in users}
    for s in splits:
        assert not set(s["train"]) & set(s["held"])
        assert set(s["held"]) == {u for u in folds if folds[u]==s["fold"]}
    for i,r in pred.items():
        assert all(r[k]==events[i][k] for k in ("u","i","q","t","first"))
        assert r["first"] and labels[i]==r["y"] and r["fold"]==f'{r["t"][:7]}_{folds[r["u"]]}'
    samples = []
    for u,group in groupby(events,lambda r:r["u"]):
        history = list(group)
        assert len(history)==199 and all(a["t"]<=b["t"] for a,b in zip(history,history[1:]))
        # Keep references after matches as well as censored records.
        log = {}
        pairs(history,items,labels,pred,log)
        samples.extend(log.values())
    ok = [r for r in samples if "missed" in r]
    assert len({r["next_i"] for r in ok})==len(ok)
    dump(out/"samples.jsonl", samples)
    result = dict(wrong=sum(1-r["y"] for r in preds),anchors=len(samples),
                  anchor_users=len({r["u"] for r in samples}), censored=len(samples)-len(ok),
                  any_later=score(ok), delay_ge_24h=score([r for r in ok if r["hours"]>=24]),
                  delay_lt_24h=score([r for r in ok if r["hours"]<24]))
    save(out/"metrics.json",result)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    name = sys.argv[1]
    assert name.isidentifier()
    out = ROOT/"error_followup_20261218_r1"/name
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__,out/"pilot.py")
    save(out/"status.json",dict(status="running"))
    try:
        run(out)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("CPU only. Training pool. No updates.\n",encoding="utf8")
    save(out/"status.json",dict(status="done"))
