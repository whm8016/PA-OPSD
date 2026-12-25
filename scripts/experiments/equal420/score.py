"""Original LongTutor Content scoring with a capped ledger and paired development readout."""
import random
from collections import Counter

import numpy as np

from ..dk_teacher128.grade import budget, execute, last
from ..opd_evolution_research import content_deck as deck
from .prepare import BASELINES, OLD_JOINT, OLD_SFT, RUN, encode_rows, read, rows, sha, write

DIMENSIONS = ("history_score", "strategy_score", "coherence_score", "comprehension_score")


def compare(records, arm):
    x = np.array([np.nan if row["equal"] is None else row["equal"] for row in records])
    y = np.array([row[arm] for row in records])
    differences = x-y
    valid = np.isfinite(differences)
    filled = [np.where(valid, differences, bound-y) for bound in (1.0, 5.0)]
    qi = np.unique([row["qid"] for row in records], return_inverse=True)[1]
    clusters = np.eye(int(qi.max())+1)[qi]
    counts = clusters.sum(axis=0)
    boot = np.random.default_rng(42).integers(len(counts), size=(20_000, len(counts)))
    total = counts[boot].sum(axis=1)
    resampled = [((z@clusters)[boot].sum(axis=1)/total) for z in filled]
    return dict(n=int(valid.sum()), denominator=len(x),
                observed=float(np.mean(differences[valid])) if valid.any() else None,
                full_mean_range=[float(z.mean()) for z in filled],
                ci=[float(np.quantile(resampled[0],0.025)),float(np.quantile(resampled[1],0.975))],
                win=int((differences>0).sum()),tie=int((differences==0).sum()),loss=int((differences<0).sum()))


def summarize(stage, directory, jobs, answers, refs):
    plan=read(RUN/"plan.json")
    assert all(sha(p)==digest for p,digest in plan["baseline_sha"].items())
    baselines = rows(BASELINES)
    old_joint, old_sft = [rows(p) for p in (OLD_JOINT, OLD_SFT)]
    ledger=directory/"calls"
    paired=[]
    gold_labels = {r["_key"]:r["diagnosis"] for r in refs}
    conf=Counter()
    for j,a,b,u,v in zip(jobs,answers,baselines,old_joint,old_sft,strict=True):
        assert len({j["id"],a["id"],b["id"],u["id"],v["id"]})==1
        raw=last(j,ledger)
        scores=raw.get("scores")
        for key in ("prediction","prompt"):
            assert a[key] == u[key] == v[key]
        gold=gold_labels[a["id"]]
        conf[(gold,a["prediction"])]+=1
        assert raw.get("key")==j["key"] or not raw
        paired.append(dict(id=a["id"], qid=b["qid"], equal=None if scores is None else sum(scores[k] for k in DIMENSIONS)/4,
                           joint42=b["data"]["joint42"]["scores"][4], sft42=b["data"]["sft42"]["scores"][4],
                           equal_scores=scores, official=raw, equal_reply=a["content"], joint42_reply=u["content"],
                           sft42_reply=v["content"], diagnosis_prediction=a["prediction"], diagnosis_gold=gold))
    assert len(paired)==140 and len({p["qid"] for p in paired})==92
    totals, retries=budget(ledger)
    values=[r["equal"] for r in paired if r["equal"] is not None]
    baseline_means={name:float(np.mean([r[name] for r in paired])) for name in ("joint42","sft42")}
    assert round(baseline_means["joint42"],3)==3.191 and round(baseline_means["sft42"],3)==2.979
    labels=sorted({t for pair in conf for t in pair})
    assert len(labels)==4
    n=len(paired)
    diag={"matrix":[[conf[(a,b)] for b in labels] for a in labels],"labels":labels,
          "n":n,"correct":sum(conf[(l,l)] for l in labels),
          "macro_f1":sum(2*conf[(l,l)]/sum(conf[(a,l)]+conf[(l,a)] for a in labels) for l in labels)/4,
          "recall":{l:conf[(l,l)]/sum(conf[(l,b)] for b in labels) for l in labels},
          "counts":{l:sum(conf[(l,b)] for b in labels) for l in labels},
          "api":0,"source":"matched external predictions, not direct model supervision"}
    usage=Counter()
    for p in ledger.glob("*.json"):
        usage.update({k:int(v) for k,v in (read(p).get("usage") or {}).items() if isinstance(v,(int,float))})
    summary=dict(stage=stage,valid=len(values),n=n,seed=42, bootstrap=20000,
                 equal_mean=float(np.mean(values)) if values else None,
                 equal_full_mean_range=[(sum(values)+(n-len(values))*x)/n for x in (1,5)],
                 baselines=baseline_means,pairs={arm:compare(paired,arm) for arm in baseline_means},
                 requests=totals,retries=retries,usage=dict(usage),scores_protocol=read(directory/"config.json"),
                 diagnosis=diag,verified=read(RUN/stage/"verified.json"))
    encode_rows(directory/"paired.jsonl",paired)
    write(directory/"summary.json",summary)
    print(summary)
    return summary


def score(tag):
    directory=RUN/"score01"
    verification=read(RUN/tag/"verified.json")
    reply=RUN/tag/"result/generate/responses.jsonl"
    assert verification["mode"]=="formal" and sha(reply)==verification["sha"]
    answers=rows(reply)
    sc, refs=deck.source()
    assert len(answers)==len(refs)==140
    directory.mkdir(exist_ok=True)
    existing=directory/"jobs.jsonl"
    jobs=[]
    for i,(answer,ref) in enumerate(zip(answers,refs,strict=True)):
        assert answer["id"]==ref["_key"]
        pred,gold=[sc._norm_text(x) for x in (answer["content"],ref["content"])]
        jobs.append(dict(slot=f"equal_{i:03}",id=answer["id"],pred=pred,gold=gold,key=deck.bind(sc,pred,gold)))
    if not existing.exists():
        encode_rows(existing,jobs)
    assert rows(existing)==jobs
    queued=list(jobs)
    random.Random(42).shuffle(queued)
    def batches(_sc,_refs):
        return [("equal_420",queued)]
    execute(directory,160,20,batches)
    return summarize(tag,directory,jobs,answers,refs)


if __name__=="__main__":
    import sys
    score(sys.argv[1])
