"""Paired on-policy diagnostics and fixed-prefix probabilities. No external grading."""
from pathlib import Path
from collections import Counter
import json
import re
import sys
import numpy as np
from .tree import probability
from .trace import BASE, ALIGN, TOK, Tokenizer, fields, read, sha, write, load, locate, digits
from ..next_step.review import stat

ARMS=("teacher","evidence")
NAMES=("uniform",*ARMS)


def estimate(x,q):
    x=np.asarray(x,dtype=float)
    labels,ids=np.unique(q,return_inverse=True)
    assert len(ids)==len(x)>0 and np.isfinite(x).all()
    if np.equal(x,np.rint(x)).all():
        return stat(x,[str(t) for t in q])
    m=len(labels)
    sums=np.bincount(ids,weights=x)
    den=np.bincount(ids)
    w=np.random.default_rng(42).multinomial(m,[1/m]*m,size=10000)
    return dict(n=len(x),clusters=m,mean=float(x.mean()),equal=float((sums/den).mean()),
                wtl=[int(np.count_nonzero(np.sign(x)==t)) for t in (1,0,-1)],
                ci=np.quantile((w@sums)/(w@den),[.025,.975]).tolist())


def summarize(rows,names,metrics):
    assert rows and all(n in rows[0] for n in names)
    result={"n":len(rows)}
    for name in names:
        result[name]={k:float(np.mean([v[name][k] for v in rows])) for k in metrics}
    for a,b in [("evidence","teacher")]+([("teacher","uniform"),("evidence","uniform")] if "uniform" in names else []):
        result[a+"-"+b]={k:estimate([float(t[a][k])-float(t[b][k]) for t in rows],[t["q"] for t in rows]) for k in metrics}
    return result


def citation(text,q,good,visible):
    used=[x for x in re.findall(r"\[([0-9]+)\]",text) if x!=q]
    refs=set(used)
    return dict(only=bool(refs and refs<=good),none=not refs,wrong=bool(refs&(visible-good)),
                outside=bool(refs-visible),first=bool(used and used[0] in good),cited=used)


def dev(root,dirs):
    old=root.parent/"citation_prefix_20261216_r1/trace02/dev42.jsonl"
    refs=read(old)
    public=read(ALIGN/"panel01/inputs/dev.jsonl")
    guard=read(root/"guard01/dev42.jsonl")
    assert len(refs)==len(public)==len(guard)==140
    tok=Tokenizer.from_file(str(TOK))
    table=digits(lambda s:tok.encode(s,add_special_tokens=False).ids)
    records={}
    for name,folder in dirs.items():
        f=folder/"generate/responses.jsonl"
        assert sha(f)==load(folder/"verified.json")["sha256"]
        records[name]=read(f)
        assert len(records[name])==140
    result=[]
    for i,(r,p,g) in enumerate(zip(refs,public,guard,strict=True)):
        baseline=records["uniform"][i]
        q=r["q"]
        assert p["id"]==baseline["id"]==g["id"]
        h=fields(p["public"][1]["content"])[1]["可引用历史"]
        visible={x.splitlines()[0][1:-1] for x in h}-{q}
        good={x.splitlines()[0][1:-1] for x in h if x.endswith("结果: 正确")}-{q}
        options=r["choices"]
        if set(options.values())=={0,1} and set(v for v,y in options.items() if y)!=good:
            options={}
        fix=g["decision"]
        row=dict(i=i+1,q=q,id=p["id"],fixed=bool(fix),initial_failure=bool(fix and not r["only_success"]))
        for name in dirs:
            z=records[name][i]
            assert all(z[k]==baseline[k] for k in ("id","prompt","prediction"))
            seq=z["tokens"]
            assert tok.decode(seq)==z["content"] and len(seq)<=192
            decision=locate(seq,tok.decode,table,options)
            if name=="uniform":
                assert decision==fix
            same=bool(fix and len(seq)>fix["k"] and seq[:fix["k"]]==baseline["tokens"][:fix["k"]])
            row[name]=dict(**citation(z["content"],q,good,visible),cap=len(seq)==192,chars=len(z["content"]),
                           empty=not z["content"].strip(),gate=bool(decision),same=same,
                           digit=bool(decision and seq[decision["k"]] in decision["pos"]))
        assert row["uniform"]["only"]==r["only_success"]
        result.append(row)
    assert sum(t["fixed"] for t in result)==95 and sum(t["initial_failure"] for t in result)==14
    return result


def generated(root,out):
    out.mkdir()
    assert load(root/"matched02/summary.json")["mode"]=="formal"
    dirs={"uniform":BASE,**{a:root/a for a in ARMS}}
    rows=dev(root,dirs)
    write(out/"by_student.jsonl",rows)
    report={}
    for v,part in [("all",rows),("fixed",[r for r in rows if r["fixed"]]),
                   ("initial_failure",[r for r in rows if r["initial_failure"]]),
                   ("not_fixed",[r for r in rows if not r["fixed"]])]:
        report[v]=summarize(part,NAMES,["only","none","wrong","outside","first","cap","empty","chars","gate","same","digit"])
        report[v]["counts"]={n:{k:sum(t[n][k] for t in part) for k in report[v][n] if k!="chars"} for n in NAMES}
        print(v,report[v]["counts"],report[v]["evidence-teacher"]["only"])
    report["source"]={n:sha(d/"generate/responses.jsonl") for n,d in dirs.items()}
    report["updates"]={}
    for name in ARMS:
        data=read(root/name/"rollouts.jsonl")
        choices=[z["decision"] for z in data if z["decision"]]
        steps=read(root/name/"steps.jsonl")
        assert len(steps)==105 and len(data)==420
        report["updates"][name]=dict(active=len(choices),nonzero=sum(d["norm"]>0 for d in choices),
            clipped=sum(t["grad"]>1 for t in steps),signal=float(np.median([d["norm"] for d in choices])),
            teacher_favors=sum(d["teacher"]>0 for d in choices),student_favors=sum(d["student"]>0 for d in choices),
            grad_norms=np.quantile([d["norm"] for d in choices],[0,.1,.5,.9,1]).tolist())
    report["code"]=sha(Path(__file__))
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")


def scores(root,out):
    out.mkdir()
    src=root/"tree_full/measurements.jsonl"
    assert load(src.parent/"verified.json")["sha"]==sha(src)
    sample=read(root/"tree01/key.jsonl")
    rows=read(src)
    assert len(rows)==2*len(sample)==190
    lookup={(r["arm"],r["index"]):r["logs"] for r in rows}
    views=["original","reverse","average"]
    report={}
    for name in views:
        pairs=[]
        for i,t in enumerate(sample):
            r=dict(i=t["i"],q=t["qid"],shared=t["shared"])
            for arm in ARMS:
                a,b=[probability(t["tails"],v) for v in lookup[arm,i]]
                r[arm]=a if name=="original" else b if name=="reverse" else {k:(a[k]+b[k])/2 for k in a}
            pairs.append(r)
        write(out/(name+".jsonl"),pairs)
        report[name]=summarize(pairs,ARMS,list(a))
        print(name,report[name]["evidence-teacher"]["success"])
        if name=="original":
            for flag in (True,False):
                report["shared_"+str(flag)]=summarize([p for p in pairs if p["shared"]==flag],ARMS,list(a))
    report.update(code=sha(Path(__file__)),data=sha(src))
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")


if __name__=="__main__":
    assert __debug__
    {"generated":generated,"scores":scores}[sys.argv[1]](*map(Path,sys.argv[2:]))
