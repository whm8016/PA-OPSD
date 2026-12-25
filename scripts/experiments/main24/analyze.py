"""Mechanism checks. Compute differences on a fixed path, not KL between two different texts."""
import math
import sys
from collections import Counter
from statistics import mean

import numpy as np

from ..dk_joint42 import G as JOINT
from ..dk_teacher128.compare import bootstrap
from . import OLD, R, START, TEACHER, dump, lines, read, rows, sha
from .feedback import F, ORIG, checked


def interval(data, key, sub=None):
    take = [r for r in data if (sub is None or sub(r)) and r.get(key) is not None]
    if not take:
        return dict(n=0,mean=None,ci=None)
    q = [r["q"] for r in take]
    z = np.asarray([r[key] for r in take], dtype=float)
    assert np.isfinite(z).all()
    return dict(n=len(z), topics=len(set(q)), mean=float(z.mean()),
                ci=bootstrap(z,q), positive=int((z>0).sum()), negative=int((z<0).sum()),
                same=int((z==0).sum()))


def origin(tag):
    checked()
    d=R/tag
    d.mkdir()
    prev=read(JOINT/"uniform/config.json")
    assert prev["first"]==8 and prev["weights"]==[3,1] and len(prev["ids"])==420
    assert prev["parent"]==TEACHER and sha(JOINT/"uniform/adapter/adapter_model.safetensors")==START
    data=[]
    for x,y in zip(rows(ORIG),rows(F/"review.jsonl"),strict=True):
        v=x["tokens"]
        assert x["id"]==y["id"] and len(v)>8 and len(v)==len(x["kl_gradient"])
        begin=x["kl_gradient"][:8]
        data.append(dict(i=y["i"],id=y["id"],q=y["q"],n=len(v),first=v[:8],
                         triple_weight=24/(len(v)+16),equal_weight=8/len(v),
                         old_direct_grad_norm_fraction=sum(begin)/sum(x["kl_gradient"]),
                         greeting=x["response"].startswith("小同学，"),markers=y["markers"]))
    assert len(data)==128
    marks=[m for y in data for m in y["markers"]]
    by={}
    for k in ["全部","数学","历史","掌握","题干","过程","正误"]:
        a=[m for m in marks if k=="全部" or m["kind"]==k or (k=="历史" and m["kind"]!="数学")]
        by[k]=dict(spans=len(a),begin_early=sum(m["start"]<8 for m in a),
                   tokens=sum(m["end"]-m["start"] for m in a),
                   early_tokens=sum(max(0,min(8,m["end"])-m["start"]) for m in a))
    lines(d/"rows.jsonl",data)
    rd=read(OLD/"verified.json")
    v=dict(parent=START,teacher=TEACHER,old=sha(ORIG),old_verify=sha(OLD/"verified.json"),
           first_stage=sha(JOINT/"uniform/config.json"),count=len(data),committed=sha(F/"locked.json"),
           opening_multiplier=3,ce=rd["ce"],kl=rd["online"],kl_nonzero=rd["kl_nonzero"],
           people_greeting=sum(x["greeting"] for x in data),
           avg_old_weight=mean(x["triple_weight"] for x in data),avg_new_on_same_paths=mean(x["equal_weight"] for x in data),
           old_grad_share=mean(x["old_direct_grad_norm_fraction"] for x in data),buckets=by,
           people_first_eight=sum(any(m["start"]<8 for m in x["markers"]) for x in data),details=sha(d/"rows.jsonl"))
    assert v["kl"]==sum(r["n"] for r in data)
    dump(d/"verified.json",v)
    print(v)


def logdiff(prompt, control, span, side):
    a,b=span["start"],span["end"]
    x=prompt[side]["lp"]
    y=control[side]["lp"]
    assert 0<=a<b<=len(x)==len(y)
    z=[x[i]-y[i] for i in range(a,b)]
    return mean(z),z[0]


def evaluate_probe(tag,name):
    v=R/name
    d=R/tag
    d.mkdir()
    c=checked()
    path=v/"result/measurements.jsonl"
    meta=read(v/"verified.json")
    assert meta["sha"]==sha(path) and meta["steps"]==0 and meta["forward"]==128
    assert meta["lock"]==sha(F/"locked.json")
    cases=rows(F/"review.jsonl")
    results={}
    output=[]
    for control in ["clean","generic"]:
        detail=[]
        for x,y in zip(rows(path),cases,strict=True):
            assert x["i"]==y["i"] and x["id"]==y["id"]
            prompts=x["conditions"]
            a,b=prompts["feedback"],prompts[control]
            if not y["markers"]:
                assert a==b
            pairs=[(m,logdiff(a,b,m,"sample")) for m in y["markers"]]
            good,first_good=logdiff(a,b,y["tail"],"target")
            one=dict(i=x["i"],id=x["id"],q=y["q"],control=control,good=good,
                     good_first=first_good, bad_policy=mean([z[0] for m,z in pairs] or [0.]),
                     bad=mean(z[0] for m,z in pairs) if pairs else None,
                     first=mean(z[1] for m,z in pairs) if pairs else None,
                     markers=[dict(**m,delta=z[0],first=z[1]) for m,z in pairs])
            for m,z in pairs:
                cat=m["kind"]
                one[cat]=z[0]
                one[cat+"_first"]=z[1]
                if cat!="数学":
                    one["历史"],one["历史_first"]=z
            detail.append(one)
        output.extend(detail)
        types=["数学","历史","掌握","过程","正误","题干"]
        stats={k:interval(detail,k) for k in
               ["bad_policy","bad","first","good","good_first",*types,*[k+"_first" for k in types]]}
        stats["good_affected"]=interval(detail,"good",lambda r:r["bad"] is not None)
        assert stats["bad"]["n"]==c["annotated"]==stats["good_affected"]["n"]
        assert stats["bad_policy"]["n"]==stats["good"]["n"]==128
        results[control]=stats
    lines(d/"paired.jsonl",output)
    dump(d/"verified.json",dict(summary=results,data=sha(d/"paired.jsonl"),probe=sha(v/"verified.json"),
                                 protocol=sha(R/"反馈与位置约定.md"),api=0,updates=0))
    for k,x in results.items():
        print(k,{s:round(x[s]["mean"],6) for s in ["bad_policy","bad","first","good","数学","历史"]})


if __name__=="__main__":
    {"origin":origin,"probe":evaluate_probe}[sys.argv[1]](*sys.argv[2:])
