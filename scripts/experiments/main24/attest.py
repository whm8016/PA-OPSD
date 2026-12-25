"""Paired training receipts. Compare a gradient ratio only on identical sampled prefixes."""
import math
import statistics
import sys
from pathlib import Path

from . import HERE,R,OLD,START,TEACHER,read,rows,sha,lines,dump
from .verify import verify
from .feedback import F


def match_training(left,right,pilot=False):
    a,b=read(left/"verified.json"),read(right/"verified.json")
    assert a["device"]==b["device"] and a["teacher"]==b["teacher"]==TEACHER
    assert a["start"]==b["start"]==START and a["steps"]==b["steps"]==(1 if pilot else 32)
    assert a["n"]==b["n"]==(4 if pilot else 128)
    assert a["dev"]==b["dev"]==(4 if pilot else 140)
    for file in ["original.py","learn.py","deterministic.py","gpu.py","code.zip","dev.jsonl"]:
        assert sha(left/"payload"/file)==sha(right/"payload"/file)
    if a.get("backend")=="local-cuda":
        ca,cb=read(left/"bind.json"),read(right/"bind.json")
        for k in ["versions","uuid","card","local_code","base_files","policy","seed"]:
            assert ca[k]==cb[k],k
        assert read(left/"result/training_device.json")["mlp"]==read(right/"result/training_device.json")["mlp"]
    if pilot:
        assert rows(left/"result/before.jsonl")==rows(right/"result/before.jsonl")
    h,k=a["key"],b["key"]
    assert (h,k) in (("equal","control"),("feedback","equal"),("local","feedback"))
    x,y=rows(left/"payload/fit.jsonl"),rows(right/"payload/fit.jsonl")
    if h!="feedback":
        assert x==y
    else:
        assert x==rows(F/"train.jsonl")
        assert sum(i["teacher"]!=j["teacher"] for i,j in zip(x,y,strict=True))==79
        assert all(all(i[f]==j[f] for f in ["id","content","prediction","public"]) for i,j in zip(x,y,strict=True))
    return h


def check_ratio(ga,gb,l,r,ratio):
    if l==r or not any(gb[l:r]):
        return None
    measured=math.hypot(*ga[l:r])/math.hypot(*gb[l:r])
    err=abs(measured/ratio-1)
    assert err<.015,(ratio,measured,err)
    return dict(span=[l,r],ratio=measured,expect=ratio,error=err)


def ratios(r,s,key):
    assert r["id"]==s["id"] and r["tokens"]==s["tokens"] and r["prompt"]==s["prompt"]
    assert r["gold"]==s["gold"] and r["ce_gradient"]==s["ce_gradient"] and r["ce"]==s["ce"]
    assert r["weight"]==s["weight"]
    a,b=r["kl_gradient"],s["kl_gradient"]
    n=len(a)
    assert n==len(b)==len(r["tokens"]) and n>0
    start,end=r["kl_range"]
    same=r["teacher"]==s["teacher"]
    comp=[]
    if key=="equal":
        assert same and r["legacy_kl_readonly"]==s["kl"]
        assert r["kl_range"]==s["kl_range"]==[0,n]
        head=min(8,n)
        comp=[check_ratio(a,b,0,head,(n+2*head)/(3*n)),check_ratio(a,b,head,n,(n+2*head)/n)]
    elif key=="local":
        assert same and r["match"]==s["match"] and s["kl_range"]==[0,n]
        assert r["legacy_kl_readonly"]==s["legacy_kl_readonly"]
        assert not any(a[:start]+a[end:])
        if r["match"]:
            comp=[check_ratio(a,b,start,end,n/(end-start))]
        else:
            assert a==b and r["kl"]==s["kl"]
    else:
        assert key=="feedback" and r["kl_range"]==s["kl_range"]==[0,n]
        if same:
            assert a==b and r["kl"]==s["kl"]
    return dict(id=r["id"],same_teacher=same,kl=r["kl"],prior=s["kl"],
                hit=bool(r["match"]),span=[start,end],ratios=[v for v in comp if v is not None])


def pair(left,right,short):
    mode=match_training(left,right,short)
    x,y=[rows(d/"result/rollouts.jsonl") for d in [left,right]]
    s1,s2=[rows(d/"result/steps.jsonl") for d in [left,right]]
    assert len(x)==len(y)==len(s1)*4==len(s2)*4
    proof=[]
    matched_batches=0
    for n,(a,b) in enumerate(zip(s1,s2,strict=True)):
        for i in range(n*4,n*4+4):
            proof.append(ratios(x[i],y[i],mode))
        matched_batches+=1
        if (mode=="equal" or (mode=="local" and any(u["hit"] for u in proof[-4:])) or
            (mode=="feedback" and any(not u["same_teacher"] for u in proof[-4:]))):
            break
        assert a==b
    assert matched_batches>=1
    return dict(arm=mode,first_equal_batches=matched_batches,proof=proof,
                maxerr=max([z["error"] for v in proof for z in v["ratios"]] or [0.]))


def formal(tag,*names):
    d=R/tag
    d.mkdir()
    active={}
    summary={}
    events=[]
    for name in names:
        job=R/name
        pilot=R/name.replace("_fit","_smoke")
        assert verify(pilot)["steps"]==1
        info=verify(job)
        k=info["key"]
        assert k not in active and info["steps"]==32
        active[k]=job
        turns=rows(job/"result/rollouts.jsonl")
        weights=[v["weight"] for v in turns]
        assert all(abs(w-0.5)<=2**-24 for w in weights)
        if len(active)>1:
            assert weights==[v["weight"] for v in rows(next(iter(active.values()))/"result/rollouts.jsonl")]
        nwords=sum(len(v["tokens"]) for v in turns)
        assert nwords==info["tokens"]
        position_fraction=statistics.mean(sum(x["kl_gradient"][:8])/sum(x["kl_gradient"]) for x in turns)
        matches=[(i+1,x) for i,x in enumerate(turns) if x["match"]]
        used=sum(x["kl_range"][1]-x["kl_range"][0] for i,x in matches)
        assert info["matches"]==len(matches)
        for i,x in matches:
            events.append(dict(arm=k,i=i,id=x["id"],text=x["response"],match=x["match"],range=x["kl_range"],
                 kl=x["kl"],nonzero=sum(t>0 for t in x["kl_gradient"])))
        summary[k]=dict(verified=sha(job/"verified.json"),run=job.name,subject_count=128,
             tokens=nwords,selected=info["kl"],fraction=info["kl"]/nwords,triggered=len(matches),
             segment_tokens=used,untriggered_tokens=info["kl"]-used,
             matches=info["matched_kinds"],first_eight_grad_share=position_fraction,
             maxerr=info["max_relative_error"],weight_deviation=max(abs(w-.5) for w in weights),
             first=info["first"]["weights_sha256"])
    links={}
    for k,j in [("equal","control"),("feedback","equal"),("local","feedback")]:
        if k not in active or j not in active:
            continue
        a,b=active[k],active[j]
        pre=pair(R/a.name.replace("_fit","_smoke"),R/b.name.replace("_fit","_smoke"),True)
        trained=pair(a,b,False)
        assert trained["proof"][:4]==pre["proof"]
        links[k+"_"+j]=trained
    lines(d/"hits.jsonl",events)
    data=dict(api=0,groups=summary,anchors=links,locations=sha(d/"hits.jsonl"))
    dump(d/"verified.json",data)
    print({k:[v["triggered"],v["selected"],v["tokens"]] for k,v in summary.items()})


if __name__=="__main__":
    formal(*sys.argv[1:])
