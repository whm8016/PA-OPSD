"""Offline verification of saved forecasts and coverage of real within-question contrasts."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[key]="1"
from itertools import combinations
from collections import Counter,defaultdict
import numpy as np
from sklearn.metrics import roc_auc_score
from direct import BASE,SRC,ROOT,NAMES,read,sha,dump,save
from pathlib import Path
import sys,shutil,json,traceback

def audit(out):
    cfg=dict(seed=1218,bootstrap=5000,api=0,inputs={})
    def fetch(f):
        cfg["inputs"][str(f.relative_to(ROOT))]=sha(f)
        return read(f)
    train=fetch(BASE/"direct_train01/predictions.jsonl")
    external=fetch(BASE/"direct_public01/predictions.jsonl")
    spec=[("train",train,"direct_train01"),("stage",[a for a in external if a["u"]<=560],"direct_public01"),
          ("dev",[a for a in external if a["u"]>560],"direct_public01")]
    events=sum((fetch(SRC/f/"events.jsonl") for f in ("inventory01","replica01")),[])
    labels=[r["y"] for f in ("inventory01","replica01") for r in fetch(SRC/f/"labels.jsonl")]
    people=sum((fetch(SRC/f/"samples.jsonl") for f in ("inventory01","replica01")),[])
    assert len({p["id"].split("||")[0] for p in people})==700
    by={r["i"]:r for r in train+external}
    assert len(by)==len(train)+len(external)
    for name in ["direct_train01","direct_public01"]:
        raw={r["i"]:r for r in fetch(BASE/name/"samples.jsonl")}
        for c in fetch(BASE/name/"checks.jsonl"):
            tr=[raw[i] for i in c["train_ids"]]
            te=[by[i] for i in c["test_ids"]]
            assert all(a["u"]<=420 and a["next_t"][:7]<c["month"] for a in tr)
            assert all(a["t"][:7]==c["month"] for a in te)
            assert not {a["u"] for a in tr}&{a["u"] for a in te}
            assert all(labels[a["i"]]==0 and a["missed"]==1-labels[a["next_i"]] and
                       events[a["i"]]["t"]<events[a["next_i"]]["t"] for a in tr+te)
    outstats={}
    for name,z,folder in spec:
        users=defaultdict(list)
        for r in z:users[r["u"]].append(r)
        pp=[]
        for u,g in users.items():
            if len(set(a["missed"] for a in g))<2:continue
            check=[roc_auc_score([a["missed"] for a in g],[a["p"][k] for a in g]) for k in NAMES]
            pairs=[(a,b) for a in g for b in g if a["missed"] and not b["missed"]]
            for a,b in pairs:
                d=[float(a["p"][m]>b["p"][m])+.5*(a["p"][m]==b["p"][m]) for m in NAMES]
                pp.append((u,a["next_cluster"],b["next_cluster"],1/len(pairs),d))
            assert np.allclose(np.mean([a[-1] for a in pp[-len(pairs):]],0),check,rtol=0,atol=1.e-12)
        # Student weights and common iid Exp(1) weights on future item clusters.
        # Each pair carries one weight per distinct future cluster. This is a sensitivity analysis.
        u,a,b,w,d=zip(*pp)
        _,ui=np.unique(u,return_inverse=True)
        _,ci=np.unique(a+b,return_inverse=True)
        ia,ib=np.split(ci,2)
        d=np.array(d)
        stats=json.loads((BASE/folder/(name+".json")).read_text("utf8"))
        ref=[stats["auc"][k][0] for k in NAMES]
        assert np.allclose(np.average(d,axis=0,weights=w),ref,rtol=0,atol=1.e-12)
        dif=d[:,[3]]-d[:,[1,2,4,5]]
        rng=np.random.default_rng(1218)
        result=[]
        for _ in range(100):
            uw=rng.exponential(size=(50,max(ui)+1))
            cw=rng.exponential(size=(50,max(ci)+1))
            W=w*uw[:,ui]*cw[:,ia]*np.where(ia==ib,1,cw[:,ib])
            result.append((W@dif)/W.sum(axis=1,keepdims=True))
        bounds=np.quantile(np.vstack(result),[.025,.975],axis=0)
        outstats[name]=dict(users=int(max(ui)+1),pairs=len(pp),clusters=int(max(ci)+1),
                            weighted_interval=dict(zip(["total","tag","other","rotate"],bounds.T.tolist())))
    it={r["q"]:r for r in fetch(SRC/"replica01/items.jsonl")}
    routes={r["q"]:set(r["paths"]) for r in fetch(BASE/"routes01/items.jsonl")}
    old=fetch(ROOT/"grounded_opd_bupt_20261215_r1/uniform/generate/responses.jsonl")
    scores=fetch(ROOT/"math_weight_20261216_r1/model_stats01/paired.jsonl")
    panel=[]
    for p,t,s in zip(people[560:],old,scores,strict=True):
        q=p["current"];u=p["u"]
        assert p["id"]==t["id"]==s["id"] and s["qid"]==q
        prior=events[(u-1)*199:u*199]
        h=[dict(q=x["q"],y=labels[x["i"]],t=x["t"]) for x in prior if x["first"] and x["t"]<p["time"]
            and it[x["q"]]["cluster"]!=it[q]["cluster"] and routes[x["q"]]&routes[q]]
        panel.append(dict(u=u,q=q,diagnosis=t["prediction"],past=h,content=t["content"],score=s["scores"]["uniform"]))
    dump(out/"samples.jsonl",panel)
    same=[(a,b) for a,b in combinations(panel,2) if a["q"]==b["q"]]
    matched=[]
    for a,b in same:
        if a["diagnosis"]!=b["diagnosis"]:continue
        diff=[x["q"] for x in a["past"] for y in b["past"] if x["q"]==y["q"] and x["y"]!=y["y"]]
        matched.append(dict(i=a["u"],j=b["u"],q=a["q"],both=bool(a["past"] and b["past"]),opposite=diff))
    dump(out/"matched.jsonl",matched)
    outstats["contrasts"]=dict(same=len(same),same_diag=len(matched),both=sum(a["both"] for a in matched),
        opposite=sum(bool(a["opposite"]) for a in matched),questions=len({a["q"] for a in matched if a["opposite"]}),
        people=len({a[k] for a in matched if a["opposite"] for k in ("i","j")}))
    save(out/"config.json",cfg)
    save(out/"verified.json",outstats)
    print(outstats)
if __name__=="__main__":
    assert sys.argv[1].isidentifier()
    out=BASE/sys.argv[1]
    out.mkdir(exist_ok=False)
    for f in ("audit_direct.py","direct.py","pilot.py"):shutil.copyfile(Path(__file__).with_name(f),out/f)
    save(out/"status.json",dict(status="running"))
    try:audit(out)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("Offline. Pairwise scores and original predictions matched.",encoding="utf8")
    save(out/"status.json",dict(status="done"))
