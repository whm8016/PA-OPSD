"""Score fixed timing controls. Treat 64 draws as one Monte Carlo average per event."""
from collections import defaultdict
import numpy as np
from .common import checked, data, dump, lines
from .score_history import cl_ci

ARMS = ("A", "global", "volume", "window", "D")
PAIRS = (("window","A"),("window","global"),("volume","global"),("window","volume"),
         ("window","strict"),("window","broad"),("D","A"))


def within(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    result = []
    for k, group in groups.items():
        correct = [r for r in group if r["y"]]
        wrong = [r for r in group if not r["y"]]
        r = {key:k, "ok":len(correct), "wrong":len(wrong), "auc":{}}
        if correct and wrong:
            for arm in ARMS:
                pos = np.array([x["p"][arm] for x in correct])
                neg = np.array([x["p"][arm] for x in wrong])
                delta = pos[:,None] - neg[None,:]
                r["auc"][arm] = float(np.mean((delta>0)+0.5*(delta==0)))
        result.append(r)
    use = [r for r in result if r["auc"]]
    auc = np.array([[v["auc"][k] for k in ARMS] for v in use])
    return result, dict(total=len(groups),both=len(use),excluded=len(groups)-len(use),
        events=sum(r["ok"]+r["wrong"] for r in use),
        pairs=sum(r["ok"]*r["wrong"] for r in use),
        auc={k:float(v) for k,v in zip(ARMS,auc.mean(0),strict=True)})


def logloss(prob,y):
    p = np.asarray(prob)
    assert np.all((0<p)&(p<1)) and y in (0,1)
    return float(np.mean(-np.log(p) if y else -np.log1p(-p)))


def evaluate(rows):
    g = np.array([r["student"] for r in rows])
    t = np.array([r["cluster"] for r in rows])
    people, idx, count = np.unique(g,return_inverse=True,return_counts=True)
    weights = 1 / (len(people)*count[idx])
    assert np.isclose(sum(weights),1)
    losses = {k:np.array([r["loss"][k] for r in rows]) for k in (*ARMS,"strict","broad")}
    pairs = np.array([losses[a]-losses[b] for a,b in PAIRS]).T
    by_stu = cl_ci(pairs,weights,g)
    by_tmp = cl_ci(pairs,weights,t)
    return dict(n=len(rows),students=len(people),templates=len(set(t)),
        questions=len({r["q"] for r in rows}),
        logloss={k:float(v@weights) for k,v in losses.items()},
        changes={k:sum(r[k]>0 for r in rows) for k in ("strict","broad")},
        contrasts={a+"-"+b:dict(delta=float(weights@pairs[:,j]),
            by_student=by_stu[j],by_template=by_tmp[j]) for j,(a,b) in enumerate(PAIRS)})


def run(out, timing, initial, more):
    cfg = data.read_json(checked(timing,"settings.json"))
    z = data.read_jsonl(checked(timing,"predictions.jsonl"))
    first = data.read_jsonl(checked(initial,"paired.jsonl"))
    other = data.read_jsonl(checked(more,"paired.jsonl"))
    assert len(z)==len(first)==len(other)==8851
    records = []
    for a,b,c in zip(z,first,other,strict=True):
        assert all(a[k]==b[k]==c[k] for k in ("index","key","q","student"))
        assert b["y"]==c["y"] and np.isclose(b["p"]["A"],c["p"]["A"],rtol=1e-7,atol=1e-7)
        assert np.isclose(a["window"],c["p"]["window"],rtol=1e-7,atol=1e-7)
        y = b["y"]
        p = dict(A=b["p"]["A"], D=b["p"]["D"], volume=a["volume"], window=a["window"])
        p["global"] = c["p"]["global"]
        loss = {k:logloss(v,y) for k,v in p.items()}
        changes = {}
        for k in ("broad","strict"):
            probs = a[k]["probabilities"]
            assert len(probs) == cfg["draws"]
            changes[k] = a[k]["changes"]
            loss[k] = logloss(probs,y)
            if not changes[k]:
                assert np.isclose(loss[k],loss["window"])
        records.append(dict(**{k:b[k] for k in ("index","student","q","cluster","month","y","split")},
                            p=p,loss=loss,**changes))
    lines(out/"paired.jsonl",records)
    rank = {}
    for key in ("student","q"):
        rows, rank[key] = within(records,key)
        lines(out/(key+".jsonl"),rows)
    results = {"all":evaluate(records), "new":evaluate([r for r in records if r["split"]=="audit"]),
               "rank":rank, "draws":cfg["draws"], "plan":cfg["plan"]}
    for k in ("broad","strict"):
        results[k+"_changed"] = evaluate([r for r in records if r[k]])
    dump(out/"results.json",results)
    for k in ("all","new"):
        print(k,results[k]["logloss"],results[k]["changes"])
    print(rank)
