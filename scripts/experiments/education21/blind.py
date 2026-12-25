"""Offline, within-person deduplication, locked AI readings and paired analysis."""
import json, hashlib, sys, shutil
from pathlib import Path
from collections import Counter
from itertools import groupby
import re
import numpy as np

from .probe import OUT, SRC, ARMS, read, rows, sha, dump, lines, contract

METRICS=["error","progress","undecided","answer","fiction","personal","invented","ref","empty"]
PRIMARY=["error","progress","undecided","answer","invented","ref","empty"]

def digest(x):
    return hashlib.sha256(x.encode("utf8")).hexdigest()

def prepare(job,batch):
    v=read(job/"verified.json")
    assert v["ok"] and v["n"]==128 and not v["smoke"] and v["code"]==contract()
    assert v["raw"]==sha(job/"result/first.jsonl")
    batch.mkdir()
    shutil.copy2(Path(__file__),batch/"blind.py")
    shutil.copy2(SRC/"PLAN.md",batch/"PLAN.md")
    pooled=[]
    population=rows(job/"manifest.jsonl")
    for record,meta,task in zip(rows(job/"result/first.jsonl"),population,rows(job/"payload/jobs.jsonl"),strict=True):
        i=meta["i"]
        assert i==record["i"]==task["i"]
        groups={}
        for a in ARMS:
            content=record["outputs"][a]["content"]
            groups.setdefault(content,[]).append(a)
        public=task["chats"]["public"][1]["content"]
        body,tail=public.split("\n学情记录\n")
        card=json.loads(tail.split("\n预测诊断：")[0])
        docs=card["可引用历史"]
        pooled.append((digest("edu21/people/"+meta["id"]),i,body,docs,groups))
    hidden=[]; material=[]
    for _,i,body,docs,groups in sorted(pooled):
        seq=[]
        for text in sorted(groups,key=lambda s:digest("edu21/answers/"+str(i)+"/"+s)):
            blind=len(hidden)+1
            hidden.append(dict(blind=blind,i=i,arms=groups[text],sha=digest(text)))
            seq.append(dict(blind=blind,text=text))
        material.append(dict(body=body,docs=docs,answers=seq))
    assert len(material)==128 and sum(len(a["arms"]) for a in hidden)==384
    lines(batch/"masked.jsonl",material)
    lines(batch/"key.jsonl",hidden)
    dump(batch/"init.json",dict(source=str(job),receipt=sha(job/"verified.json"),
        files={p.name:sha(p) for p in batch.iterdir()},people=128,unique=len(hidden),gpu=0,api=0))

def index(folder):
    a=read(folder/"init.json")
    assert all(sha(folder/k)==v for k,v in a["files"].items())
    return a

def brief(raw):
    return re.sub(r" +"," ",raw.split("\n知识点:")[0].replace("$","").replace("【图】","▣").replace("\n"," ")).strip()

def show(folder,lo,hi):
    index(folder)
    for p in rows(folder/"masked.jsonl")[lo-1:hi]:
        print("◆",brief(p["body"]),p["body"].split("时间: ")[-1][:10])
        for doc in p["docs"]:
            print("✓" if doc.endswith("正确") else "×",doc.split("时间: ")[-1][:10],brief(doc))
        for x in p["answers"]:print(x["blind"],x["text"].replace("\n"," ").replace("$","") or "<空>")

def lock(folder,start,end,notes):
    seed=index(folder)
    assert 1<=start<=end<=128
    packet=rows(folder/"masked.jsonl")[start-1:end]
    seq=[x for a in packet for x in a["answers"]]
    markup=[]
    for one,x in zip(notes.strip().splitlines(),seq,strict=True):
        num,key,reason=one.strip().split(" ",2)
        assert int(num)==x["blind"] and re.fullmatch(r"[EPUN](?:A)?(?:F)?(?:H)?",key) and reason.strip()
        assert not ("P" in key and "A" in key)
        assert bool(x["text"]) or key=="U"
        markup.append(dict(blind=int(num),key=key,reason=reason,sha=digest(x["text"])))
    lines(folder/f"marks_{start:03}_{end:03}.jsonl",markup)

def analyze(job,folder,out):
    seed=index(folder)
    assert seed["source"]==str(job) and seed["receipt"]==sha(job/"verified.json")
    checked=[]
    for f in sorted(folder.glob("marks*.jsonl")):checked+=rows(f)
    assert [t["blind"] for t in checked]==list(range(1,seed["unique"]+1))
    out.mkdir()
    dump(out/"lock.json",dict(n=len(checked),inputs={f.name:sha(f) for f in folder.iterdir()}))
    original=rows(job/"result/first.jsonl")
    people=rows(job/"manifest.jsonl")
    A=np.zeros((128,3,len(METRICS)),dtype=int)
    touched=set()
    detail=[]
    for mark,key in zip(checked,rows(folder/"key.jsonl"),strict=True):
        i=key["i"]
        assert key["blind"]==mark["blind"] and key["sha"]==mark["sha"]
        for arm in key["arms"]:
            j=ARMS.index(arm)
            assert (i,j) not in touched
            touched.add((i,j))
            text=original[i]["outputs"][arm]["content"]
            assert digest(text)==key["sha"]
            k=mark["key"]
            flags=[k[0]=="E",k[0]=="P",k[0]=="U","A" in k,"F" in k,"H" in k,"F" in k or "H" in k,
                   bool(re.search(r"\[\d+\]|第\s*\d{2,}\s*题|题号\s*\d+",text)),not text.strip()]
            A[i,j,:]=flags
            detail.append(dict(i=i,a=arm,**mark,text=text,**dict(zip(METRICS,flags))))
    assert len(touched)==384 and len(people)==128
    assert all((A[x["i"],0]==A[x["i"],1:]).all() for x in people if not x["active"])
    lines(out/"detail.jsonl",sorted(detail,key=lambda z:(z["i"],z["a"])))
    info=dict(people=128,unique=len(checked),names=METRICS,counts={},paired={},gpu=0,api=0)
    for group in ["all","trigger","off","altitude","diagram","division"]:
        sel=np.array([group=="all" or group=="trigger" and x["active"] or group=="off" and not x["active"] or x["group"]==group for x in people])
        info["counts"][group]=dict(n=int(sel.sum()),**{a:dict(zip(METRICS,A[sel,j,:].sum(axis=0).tolist())) for j,a in enumerate(ARMS)})
    labels,c=np.unique([z["cluster"] for z in people],return_inverse=True)
    rng=np.random.default_rng(42)
    reps=rng.multinomial(len(labels),np.ones(len(labels))/len(labels),size=5000)[:,c]
    info["clusters"]=len(labels)
    for j,a in enumerate(ARMS[:2]):
        diff=A[:,2]-A[:,j]
        rates=(reps@diff)/reps.sum(axis=1)[:,None]
        lo,hi=np.quantile(rates,[.025,.975],axis=0)
        info["paired"][a]={m:dict(delta=float(diff[:,i].mean()),more=int(sum(diff[:,i]>0)),less=int(sum(diff[:,i]<0)),
            interval=[float(lo[i]),float(hi[i])]) for i,m in enumerate(METRICS)}
    keep=info["paired"]["generic"]["error"]["interval"][1]<0
    for z in info["paired"].values():
        keep=keep and z["error"]["delta"]<0 and z["progress"]["delta"]>=0 and all(z[m]["delta"]<=0 for m in PRIMARY[2:])
    info["allow"]=bool(keep)
    dump(out/"result.json",info)
    dump(out/"verified.json",dict(ok=True,files={f.name:sha(f) for f in out.iterdir()}))
    return info

if __name__=="__main__":
    op,s,d,*rest=sys.argv[1:]
    if op=="prepare":prepare(OUT/s,OUT/d)
    elif op=="show":show(OUT/s,int(d),int(rest[0]))
    elif op=="mark":lock(OUT/s,int(d),int(rest[0]),sys.stdin.read())
    elif op=="score":analyze(OUT/s,OUT/d,OUT/rest[0])
    else:raise ValueError(op)
