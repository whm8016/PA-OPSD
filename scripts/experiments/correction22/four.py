"""Exploratory paired comparison with the previous two full-demonstration arms. No grading."""
import sys
import numpy as np
from . import BASE,PREV,R,P,hidden,sha,read,rows,dump,lines,qid
from .compare import grades,matrix
from .grade import fit_jobs,CFG,deck
from .panel import get_plan
from .initial import align,original
from ..tutor_loss20 import R as PRIOR
from ..dk_teacher128.compare import bootstrap,pair

OLD={"demo":"eval01","jointdk":"eval02"}
SIDE=[("mix","ce"),("jointdk","demo"),("ce","demo"),("mix","jointdk")]
SIGN={"mix":1,"ce":-1,"jointdk":-1,"demo":1}
PLAN=R/"四组配对约定.md"

def align_sources(jobs):
    current=get_plan()
    old=read(PREV/"plan.json");base=read(PRIOR/"plan.json")
    assert old["parent_plan"]==sha(PRIOR/"plan.json")
    assert current["parent"]==old["base"]==BASE and old["sealed"]==current["sealed"]==False
    assert all(current[k]==old[k] for k in ("fit","dev","seed","lr","batch","steps"))
    assert base["deployment"]==current["deployment"] and base["revision"]==current["revision"]
    anchor,_=original()
    fit=None;receipts={}
    for k,job in jobs.items():
        d=job/"payload"
        v=read(job/"verified.json")
        assert v["bind"]==sha(d/"bind.json")
        spec=read(d/"bind.json")
        assert spec["key"]==v["key"]==k and not spec["smoke"] and not v["smoke"]
        assert spec["parent"]==v["unmodified_teacher"]==BASE
        assert spec["plan"]==sha(job.parent/"plan.json")
        assert v["n"]==140 and v["fit"]==128 and v["steps"]==32 and v["deterministic"]
        if k in OLD:assert spec["method"]=={"demo":"demo","jointdk":"forward"}[k]
        else:assert spec["weights"]=={"ce":[1.,0.],"mix":[.5,.5]}[k]
        assert all(sha(d/t)==h for t,h in spec["sha"].items())
        assert all(sha(d/t)==sha(P/t) for t in ("code.zip","gpu.py","dev.jsonl"))
        current_fit=[{f:x[f] for f in ("id","prediction","public","teacher","content")} for x in rows(d/"fit.jsonl")]
        assert [x["id"] for x in current_fit]==current["fit"]
        if fit is None:fit=current_fit
        else:assert fit==current_fit
        assert v["sha"]==sha(job/"result/responses.jsonl")==read(job/"returned.json")["files"]["result/responses.jsonl"]
        align(anchor,rows(job/"result/responses.jsonl"))
        assert len(rows(job/"result/steps.jsonl"))==32
        receipts[k]=dict(path=str(job),bind=v["bind"],verified=sha(job/"verified.json"),answers=v["sha"],student=v["student"])
    return receipts

def compute(data,ids):
    assert set(data)==set(SIGN) and all(len(x)==len(ids)>0 for x in data.values())
    x={k:np.asarray(a,float) for k,a in data.items()}
    for val in x.values():
        assert val.ndim==1 and np.all(np.isnan(val)|((1<=val)&(val<=5)))
    combined=sum(sign*x[k] for k,sign in SIGN.items())
    valid=np.isfinite(combined)
    z=combined[valid]
    bounds=[float(sum(s*np.nan_to_num(x[k],nan=lo if s>0 else hi) for k,s in SIGN.items()).mean()) for lo,hi in ((1,5),(5,1))]
    delta=dict(n=len(ids),q=len(set(ids)),compared=len(z),all_bounds=bounds,mean=float(z.mean()) if len(z) else None,
        ci=bootstrap(z,ids) if valid.all() else None,plus=int(sum(z>0)),equal=int(sum(z==0)),minus=int(sum(z<0)))
    edges={a+"-"+b:pair(x[a],x[b],ids) for a,b in SIDE}
    if valid.all():
        assert abs(delta["mean"]-(edges["mix-ce"]["mean"]-edges["jointdk-demo"]["mean"]))<1e-10
        assert abs(delta["mean"]-(edges["mix-jointdk"]["mean"]-edges["ce-demo"]["mean"]))<1e-10
    return dict(valid={k:int(np.isfinite(v).sum()) for k,v in x.items()},change=delta,edges=edges)

def run(tag,scored,labels):
    dest=R/tag;dest.mkdir()
    jobs={k:PREV/(k+"_fit01") for k in OLD}
    sources={k:PREV/a for k,a in OLD.items()}
    if scored!="validate":
        fits=fit_jobs(labels)
        for k in ("ce","mix"):
            jobs[k]=fits[k];sources[k]=R/scored
    else:assert not labels
    receipts=align_sources(jobs)
    dev=rows(P/"dev.jsonl");ids=[qid(x) for x in dev]
    assert len(ids)==140 and len(set(ids))==92
    scores={}
    sc,refs=deck.source()
    ref={z["_key"]:sc._norm_text(z["content"]) for z in refs}
    assert len(ref)==140
    for k,d in sources.items():
        r=grades(d)[k]
        parent=PREV if k in OLD else R
        req=rows(parent/"content"/(k+".jsonl"))
        assert read(d/"verified.json")["config"]==CFG
        assert all((x["id"],i,h["key"])==(z["id"],z["index"],z["key"]) and x["id"]==h["id"]
            for i,(x,z,h) in enumerate(zip(dev,r,req,strict=True)))
        for y,h in zip(rows(jobs[k]/"result/responses.jsonl"),req,strict=True):
            assert (y["id"],sc._norm_text(y["content"]),ref[y["id"]])==(h["id"],h["pred"],h["gold"])
            assert deck.bind(sc,h["pred"],h["gold"])==h["key"]
        scores[k]=matrix(r)[:,0]
        receipts[k].update(grading=sha(d/"verified.json"),request=sha(parent/"content"/(k+".jsonl")))
    stats=compute(scores,ids) if scored!="validate" else {}
    per=[]
    for i,q in enumerate(ids):
        values={k:(float(v[i]) if np.isfinite(v[i]) else None) for k,v in scores.items()}
        diff=None if not stats or None in values.values() else sum(s*values[k] for k,s in SIGN.items())
        per.append(dict(i=i,id=dev[i]["id"],q=q,values=values,difference=diff))
    lines(dest/"paired.jsonl",per)
    result=dict(protocol=sha(PLAN),groups=receipts,n=140,q=92,source=scored,
            data=sha(dest/"paired.jsonl"),training=0,api=0,estimates=stats)
    dump(dest/"verified.json",result)
    print(list(jobs),stats)

if __name__=="__main__":
    hidden()
    tag,scored,*labels=sys.argv[1:]
    assert tag.isalnum() and scored.isalnum()
    run(tag,scored,labels)
