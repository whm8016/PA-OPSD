"""Does the same frozen decision rule have a signal in pre-error historical replays?
Condition on observability. No predictions use the subsequent event as input.
"""
import sys,traceback,json,shutil
from collections import defaultdict
from pathlib import Path
from direct import BASE,SRC,read,dump,save,sha
import numpy as np
from sklearn.metrics import roc_auc_score

def summarize(g):
    users=defaultdict(list)
    for a in g:users[a["u"]].append(a)
    metrics=[];pairs=[]
    for u,rows in users.items():
        y=np.array([a["y"] for a in rows])
        p=np.array([[a[k] for k in ("total","local","rotate")] for a in rows])
        metrics.append(((y[:,None]-p)**2).mean(0))
        if len(set(y))>1:pairs.append([roc_auc_score(y,v) for v in p.T])
    def report(z):
        z=np.array(z)
        a=np.column_stack([z,z[:,1]-z[:,0],z[:,1]-z[:,2]])
        w=np.random.default_rng(1218).multinomial(len(a),[1/len(a)]*len(a),size=10000)
        lo,hi=np.quantile((w@a)/len(a),[.025,.975],axis=0)
        return {k:[v,l,h] for k,v,l,h in zip(("total","local","rotate","local-total","local-rotate"),a.mean(0),lo,hi)}
    changes={}
    for name,v in (("to_ask",True),("to_hint",False)):
        z=[r for r in g if (r["total"]>=.75)!=v and (r["local"]>=.75)==v]
        changes[name]=dict(n=len(z),correct=sum(r["y"] for r in z),users=len({r["u"] for r in z}))
    return dict(n=len(g),users=len(users),mixed=len(pairs),evidence=sum(r["support"]>0 for r in g),
        rotated=sum(int(r["local"]!=r["rotate"]) for r in g),changed=changes,within=report(pairs),brier=report(metrics))

def run(out):
    files=[BASE/d/"predictions.jsonl" for d in ("direct_train01","direct_public01")]
    f=BASE/"routes01/items.jsonl"
    catalog={r["q"]:r for r in read(f)}
    events=[];lab=[];other=[]
    for d in ("inventory01","replica01"):
        e,y=[SRC/d/(k+".jsonl") for k in ("events","labels")]
        events+=read(e);lab+=read(y);other.extend([e,y])
    save(out/"config.json",dict(steps=0,api=0,seed=1218,inputs={str(k):sha(k) for k in files+[f]+other},
        rule=sha(BASE/"两种帮助程度约定.md")))
    paths={k:set(r["paths"]) for k,r in catalog.items()}
    parent={k:{a.rsplit(" > ",1)[0] for a in v if a.count(" > ")>=3} for k,v in paths.items()}
    allrows=[]
    for fn in files:
        for a in read(fn):
            u,q,t=a["u"],a["q"],a["t"]
            past=defaultdict(list)
            for b in events[(u-1)*199:u*199]:
                if b["t"]>=t:break
                h=b["q"];i=b["i"]
                if not b["first"] or catalog[q]["cluster"]==catalog[h]["cluster"]:continue
                w=1. if paths[q]&paths[h] else .5 if parent[q]&parent[h] else 0.
                past[b["t"]].append((int(h),w,lab[i]["y"],i))
            means=[];focus=[]
            for tm in sorted(past):
                batch=sorted(past[tm]);w=[b[1] for b in batch];y=[b[2] for b in batch]
                means.append(sum(y)/len(y))
                if max(w):
                    focus.append((max(w),np.average(y,weights=w),np.average(y[1:]+y[:1],weights=w),[b[3] for b in batch]))
            tail=focus[-5:]
            total=sum(means)/len(means) if means else .75
            weight=sum(b[0] for b in tail)
            calc=lambda j:(2*total+sum(b[0]*b[j] for b in tail))/(2+weight)
            assert all(events[i]["t"]<t for b in tail for i in b[-1])
            assert lab[a["next_i"]]["y"]==1-a["missed"] and events[a["next_i"]]["t"]>t
            allrows.append(dict(i=a["i"],u=u,q=q,t=t,next_i=a["next_i"],support=weight,total=total,
                local=calc(1),rotate=calc(2),y=1-a["missed"],batches=[r[-1] for r in tail]))
    dump(out/"samples.jsonl",allrows)
    for k,l,h in (("train",1,420),("stage",421,560),("dev",561,700)):
        r=summarize([a for a in allrows if l<=a["u"]<=h])
        save(out/(k+".json"),r)
        print(k,r["n"],r["changed"],r["within"]["local-total"],r["brier"]["local-total"])

if __name__=="__main__":
    assert sys.argv[1].isidentifier()
    out=BASE/sys.argv[1];out.mkdir()
    shutil.copyfile(__file__,out/"bridge_check.py")
    save(out/"status.json",dict(status="running"))
    try:run(out)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("Fixed policy historical transfer.",encoding="utf8")
    save(out/"status.json",dict(status="done"))
