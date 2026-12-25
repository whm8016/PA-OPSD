"""The raw 'effective_tokens' field records draft length. Recompute actual positions for the two losses."""
import sys,math,re
from pathlib import Path
from . import R,ARMS,read,rows,sha,lines,dump,hidden

def positional(z,arm):
    k=z["k"]
    assert z["accepted"] or k==0
    assert len(z["kl_path"])==(k+1 if z["accepted"] else len(z["tokens"]))
    assert z["kl_path"]==z["tokens"][:len(z["kl_path"])]
    if z["accepted"]:assert z["gold"][:k]==z["tokens"][:k] and z["gold"][k]!=z["tokens"][k]
    pairs={}
    loss=0.
    for field,coef,target in zip(("ce","kl"),ARMS[arm],("gold","kl_path"),strict=True):
        data=z[field]
        if not coef:
            assert data is None
            pairs[field]=dict(coef=0.,active=0,nonzero=0,multiplier=0.,contribution=0.)
            continue
        count=len(z[target])-k
        assert data["count"]==count and count>0 and data["weights"]==coef
        assert data["first_index"]==len(z["prompt"])+k-1
        assert data["masked"]==k and len(data["gradient"])==k+count
        assert all(t==0 for t in data["gradient"][:k]) and all(math.isfinite(t) and t>=0 for t in data["gradient"])
        assert data["gradient"][k]>0
        c=coef*data["raw"]/4
        assert math.isclose(c,data["loss"],rel_tol=1e-5,abs_tol=1e-8)
        loss+=c
        pairs[field]=dict(coef=coef,active=count,nonzero=sum(t>0 for t in data["gradient"][k:]),
                          multiplier=coef/(4*count),contribution=c)
    assert math.isclose(z["loss"],loss,rel_tol=1e-5,abs_tol=1e-7)
    return dict(i=z["i"],step=z["step"],draft=len(z["tokens"]),k=k,edit=z["accepted"],verified_loss=loss,**pairs)

def one(folder,technical,out):
    meta=read(folder/"verified.json")
    arm=meta["key"]
    assert meta["smoke"]==technical and meta["fit"]==(4 if technical else 128)
    returned=read(folder/"returned.json")
    for f in ("result/steps.jsonl","result/rollouts.jsonl"):
        assert sha(folder/f)==returned["files"][f]
    steps=rows(folder/"result/steps.jsonl")
    by=[positional(z,arm) for z in rows(folder/"result/rollouts.jsonl")]
    assert len(by)==meta["fit"]==len(steps)*4
    assert meta["detail"]==sha(folder/"detail.jsonl")
    for x,y in zip(by,rows(folder/"detail.jsonl"),strict=True):
        assert x["i"]==y["i"] and x["edit"]==y["accepted"] and x["step"]==y["step"]
        assert all(x[k]["active"]==y[k] for k in ("ce","kl"))
    evidence=[]
    for i,t in enumerate(steps):
        group=by[4*i:4*i+4]
        assert all(y["step"]==i+1 for y in group)
        assert t["effective_tokens"]==sum(y["draft"] for y in group)
        assert math.isclose(t["loss"],sum(y["verified_loss"] for y in group),abs_tol=1e-6,rel_tol=1e-6)
        token_counts={}
        for k in ("ce","kl"):
            token_counts[k]=sum(y[k]["active"] for y in group)
            token_counts[k+"_nonzero"]=sum(y[k]["nonzero"] for y in group)
            token_counts["edited_"+k]=sum(y[k]["active"] for y in group if y["edit"])
        evidence.append(dict(step=i+1,draft=t["effective_tokens"],**token_counts))
    total={key:sum(u[key] for u in evidence) for key in evidence[0] if key!="step"}
    assert all(meta[k]==total[k] for k in ("ce","kl","edited_ce","edited_kl"))
    lines(out/(arm+"_steps.jsonl"),evidence)
    lines(out/(arm+"_people.jsonl"),by)
    return total

def run(tag,labels):
    assert tag.isalnum()
    assert len(labels)==3 and all(re.fullmatch(r"(ce|kl|mix)_(smoke|fit)\d+",s) for s in labels)
    assert set(ARMS)=={x.split("_")[0] for x in labels}
    d=R/tag;d.mkdir()
    tech="_smoke" in labels[0]
    y={x.split("_")[0]:one(R/x,tech,d) for x in labels}
    dump(d/"verified.json",dict(technical=tech,positions=y,api=0,gpu=0,steps=0,files={f.name:sha(f) for f in d.glob("*.jsonl")},
          jobs={t:sha(R/t/"verified.json") for t in labels},code=sha(Path(__file__))))
    print(y)
if __name__=="__main__":
    hidden()
    run(sys.argv[1],sys.argv[2:])
