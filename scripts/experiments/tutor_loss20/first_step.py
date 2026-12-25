"""Local paired readout of the *same* pre-update prefixes, linked to full-run receipts."""
import math
import re
from pathlib import Path
import sys
from statistics import mean
from ..dk_teacher128 import qid
from ..tutor_harness20.design import tokenizer
from .signals import get_positions
from . import BASE,R,FIT,SRC,read,sha,rows,dump,lines,hidden

def ratio(n,marked):
    places=set(marked)
    assert n>0 and len(places)==len(marked) and all(0<=i<n for i in places)
    return [(3 if i in places else 1)*n/(n+2*len(places)) for i in range(n)]

def factors(key,t,m):
    n=len(t)
    if key=="b0":return list(range(min(8,n)))
    if key in {"b5","b8"}:
        return sorted((i+(n//2 if key=="b8" else 0))%n for i in m["evidence"])
    if key=="b6":return m["operator"]
    return []

def build(tag,arms):
    assert re.fullmatch("[a-z0-9_]+",tag) and arms[:2]==["b0","b1"]
    assert len(set(arms))==len(arms) and all(re.fullmatch("b[0-8]",key) for key in arms)
    if "b4" in arms:assert "b3" in arms
    p=R/tag
    p.mkdir()
    tok=tokenizer()
    decode=lambda t:tok.decode(t,skip_special_tokens=False)
    source,states,pins,decisions={},{},{},{}
    for key in arms:
        job=R/(key+"_fit01")
        assert read(job/"verified.json")["steps"]==32
        pins[key]=sha(job/"verified.json")
        assert sha(job/"payload/fit.jsonl")==sha(FIT) and read(job/"payload/bind.json")["parent"]==BASE
        d=job/"result"
        ret=read(job/"returned.json")
        for name in ["rollouts.jsonl","supervision.jsonl"]+(["decision.jsonl"] if key in ("b5","b6","b7","b8") else []):
            assert sha(d/name)==ret["files"]["result/"+name]
        source[key]=rows(d/"rollouts.jsonl")[:4]
        states[key]=rows(d/"supervision.jsonl")[0]
        if key in ("b5","b6","b7","b8"):decisions[key]=rows(d/"decision.jsonl")[:4]
    a=source["b1"]
    fit=rows(FIT)[:4]
    assert len(a)==4 and sum(len(r["tokens"]) for r in a)==604
    exposed=[]
    people=[]
    for i,(r,x) in enumerate(zip(a,fit,strict=True)):
        assert x["id"]==r["id"]
        t=r["tokens"]
        n=len(t)
        marks=get_positions(decode,t,qid(x))
        assert decode(t)==r["response"]
        obs=dict(i=i,qid=qid(x),n=n,opening=decode(t[:8]),text=r["response"],
                 cited=marks["cited"],operators=marks["operators"],by={})
        people.append(obs)
        pos=[dict(i=i,index=j+1,token=t[j],prefix=decode(t[:j]),after=decode(t[:j+1]),
                  number=j in marks["evidence"],operator=j in marks["operator"],grad={},boosted=[]) for j in range(n)]
        for key in arms:
            v=source[key][i]
            assert all(v[k]==r[k] for k in ("id","prompt","teacher","tokens","gold","keep","ce_gradient","ce","weight"))
            g=v["kl_gradient"]
            h=r["kl_gradient"]
            assert len(g)==len(h)==n and all(u>0 and math.isfinite(u) for u in g)
            scaled=factors(key,t,marks)
            if key in decisions:
                actual=decisions[key][i]
                assert actual["tokens"]==t and actual["marks"]==marks
                if key=="b7":
                    scaled=actual["marked"]
                else:
                    assert sorted(actual["marked"])==scaled
            for j,o in enumerate(pos):
                o["grad"][key]=g[j]
                if j in scaled:o["boosted"].append(key)
            head=[u/v for u,v in zip(g[:8],h[:8])]
            tail=[u/v for u,v in zip(g[8:],h[8:])]
            obs["by"][key]=dict(head_ratio=mean(head),tail_ratio=mean(tail),marked=len(scaled),
                 logit_norm=math.hypot(*g),head_sum=math.fsum(g[:8]),all_sum=math.fsum(g))
            if key in ("b0","b1","b5","b6","b8"):
                predicted=ratio(n,scaled)
                # BF16 norms below 1e-8 can differ by <1e-9 but several percent.
                # Keep all relative outliers, including the two found in firststep01.
                bad=[]
                relative=0.
                for j,(u,v,w) in enumerate(zip(g,h,predicted,strict=True)):
                    expected=v*w
                    err=abs(u/expected-1)
                    relative=max(relative,err)
                    if err>=.015:
                        bad.append(dict(index=j+1,relative=err,expected=expected,actual=u))
                        assert abs(u-expected)<1.e-9
                obs["by"][key].update(max_relative=relative,outliers=bad)
            if key=="b4":
                assert all(math.isclose(u,4*v,rel_tol=1.e-6) for u,v in zip(g,source["b3"][i]["kl_gradient"],strict=True))
        exposed.extend(pos)
    out=dict(arms={},n=len(a),positions=len(exposed),evidence=sum(v["number"] for v in exposed),
        operator=sum(v["operator"] for v in exposed),head_number=sum(v["number"] for v in exposed if v["index"]<=8),
        head_operator=sum(v["operator"] for v in exposed if v["index"]<=8),source=pins)
    for key in arms:
        s=states[key]
        assert s["number"]==1 and s["ce_norm"]==states["b1"]["ce_norm"] and s["teacher_gradients"]==0
        assert s["student_change"]>0 and s["seed"]==42
        out["arms"][key]=dict(logit=math.hypot(*(v["grad"][key] for v in exposed)),
            flagged=sum(key in v["boosted"] for v in exposed),
            **{k:s[k] for k in ["ce_norm","kd_norm","joint_norm","cosine","student_change"]})
    lines(p/"per_token.jsonl",exposed)
    lines(p/"first_four.jsonl",people)
    dump(p/"summary.json",out)
    dump(p/"verified.json",dict(api=0,gpu=0,source=pins,files={q.name:sha(q) for q in p.iterdir()},
        code=sha(Path(__file__)),signals=sha(SRC/"signals.py")))
    print(tag,out["positions"],out["head_number"],out["head_operator"])

if __name__=="__main__":
    hidden()
    build(sys.argv[1],sys.argv[2:])
