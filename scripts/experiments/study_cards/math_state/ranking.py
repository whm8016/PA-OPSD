"""Check whether within-question/student comparisons survive matching the fitted classifier."""
from collections import defaultdict
import numpy as np
from .common import checked, data, dump, lines
from .time_score import ARMS, within
from .score_history import cl_ci

CONTRASTS = [("window","A"), ("window","global"), ("global","A"), ("D","A")]


def summarize(rows, key, block):
    # Each pair has the same question or learner. When matched, require the
    # same month, training subset, vocabulary, classifier and scaling too.
    tagged = [dict(x, cell=str(x[key])+"@"+(x["key"] if block else "*")) for x in rows]
    groups, _ = within(tagged,"cell")
    by_key = defaultdict(list)
    for g in groups:
        by_key[g["cell"].split("@")[0]].append(g)
    result = []
    for u, parts in by_key.items():
        n = sum(x["ok"]*x["wrong"] for x in parts)
        auc = {}
        if n:
            auc = {a:sum(x["auc"][a]*x["ok"]*x["wrong"] for x in parts if x["auc"])/n for a in ARMS}
        result.append(dict(identifier=u, pairs=n, auc=auc))
    chosen = [r for r in result if r["pairs"]]
    averages = {k:float(np.mean([x["auc"][k] for x in chosen])) for k in ARMS}
    delta = np.array([[r["auc"][a]-r["auc"][b] for a,b in CONTRASTS] for r in chosen])
    # Equal weight across eligible learners (questions), not across binary pairs.
    intervals = cl_ci(delta,np.ones(len(chosen)),np.array([x["identifier"] for x in chosen]))
    contrasts = {a+"-"+b:dict(delta=float(delta[:,i].mean()),ci=intervals[i])
                 for i,(a,b) in enumerate(CONTRASTS)}
    return result,dict(total=len(result), eligible=len(chosen), pairs=sum(r["pairs"] for r in result),
                       auc=averages, contrasts=contrasts)


def run(out, scores, timing):
    raw = data.read_jsonl(checked(scores,"paired.jsonl"))
    pred = data.read_jsonl(checked(timing,"predictions.jsonl"))
    expected = data.read_json(checked(scores,"results.json"))["rank"]
    for x,y in zip(raw,pred,strict=True):
        assert all(x[k]==y[k] for k in ("student","index","q"))
        x["key"] = y["key"]
    report = {}
    for key in ("q","student"):
        for match in (False,True):
            name = key+("_matched" if match else "_all")
            rows, metrics = summarize(raw,key,match)
            if not match:
                assert expected[key]["pairs"] == metrics["pairs"] and expected[key]["both"] == metrics["eligible"]
                for k in ARMS:
                    assert abs(expected[key]["auc"][k]-metrics["auc"][k]) < 1e-12
            lines(out/(name+".jsonl"),rows)
            report[name] = metrics
            print(name,metrics["eligible"],metrics["pairs"],metrics["auc"],metrics["contrasts"]["window-A"])
    dump(out/"results.json",report)
