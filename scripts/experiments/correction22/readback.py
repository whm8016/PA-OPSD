"""Blind, within-person transcripts. No model, score or treatment label is passed to the reader."""
import datetime as dt
import hashlib
import random
import re
import sys
from collections import Counter,defaultdict
from . import BASE,P,DK,R,read,rows,sha,dump,lines,header,card,qid,hidden

RUBRIC=R/"盲读口径.md"
KEYS="RCAODPUX"

def people(x):
    now=header(x).split("时间: ")[1].splitlines()[0]
    excerpt=card(x)["可引用历史"]
    for h in excerpt:
        assert h.splitlines()[0]!="["+qid(x)+"]"
        assert dt.datetime.fromisoformat(h.split("时间: ")[1].splitlines()[0])<dt.datetime.fromisoformat(now)
    return dict(stem=header(x).split("知识点:")[0].strip(),now=now,history=excerpt,
                image="image_" in header(x))

def records(examples,transcripts,seed=42022):
    rng=random.Random(seed)
    index=list(range(len(examples)))
    rng.shuffle(index)
    deck=[];key=[]
    for n,i in enumerate(index,1):
        x=examples[i]
        aliases=defaultdict(list)
        for arm,v in transcripts.items():
            assert x["id"]==v[i]["id"]
            aliases[v[i]["text"]].append(arm)
        variants=list(aliases)
        rng.shuffle(variants)
        deck.append(dict(n=n,**people(x),answers=variants))
        key.append(dict(n=n,i=i,id=x["id"],arms=[aliases[t] for t in variants]))
    return deck,key

def package(tag,mode,labels):
    with_start=mode=="devplus"
    if with_start: mode="dev"
    assert tag.isalnum() and mode in ("dev","exp")
    folder=R/tag
    folder.mkdir()
    (folder/"batches").mkdir()
    data={};sources={};aux={}
    if mode=="dev":
        from .grade import fit_jobs
        from ..tutor_loss20.history_review import scan, OFFICIAL, PINS, DEV, verified
        assert sha(DEV)==PINS[DEV]==sha(P/"dev.jsonl") and sha(OFFICIAL)==PINS[OFFICIAL]
        examples=rows(DEV); all_history=rows(OFFICIAL)
        assert len(examples)==len(all_history)==140
        if with_start:
            from .initial import original,align
            first,aux=original()
            data["sft"]=[scan(x,y,u) for x,y,u in zip(examples,first,all_history,strict=True)]
        for arm,job in fit_jobs(labels).items():
            raw,ck=verified(job)
            if with_start:align(first,raw)
            sources[arm]=ck["user_file"]
            data[arm]=[scan(x,y,u) for x,y,u in zip(examples,raw,all_history,strict=True)]
    else:
        from .experience import COLS,from_snapshot
        assert len(labels)==1 and re.fullmatch(r"experience_fit\d+",labels[0])
        job=R/labels[0]
        v=read(job/"verified.json")
        assert v["forward"]==128 and v["parent"]==BASE and v["steps"]==v["api"]==0
        directory=from_snapshot(v["source"])
        examples=rows(P/"fit.jsonl")
        assert [x["id"] for x in examples]==[d["id"] for d in rows(directory/"routing.jsonl")]
        for k in COLS:
            f=job/"result"/(k+".jsonl")
            assert sha(f)==v["checks"][k]["sha"]==read(job/"returned.json")["files"]["result/"+k+".jsonl"]
            data[k]=[dict(id=y["id"],text=y["content"],ntokens=len(y["tokens"])) for y in rows(f)]
            sources[k]=sha(f)
    deck,key=records(examples,data)
    assert len(deck)==len(examples) and sum(z["image"] for z in deck)==(54 if mode=="dev" else 46)
    for k,y in data.items():lines(folder/(k+".jsonl"),y)
    lines(folder/"blind.jsonl",deck)
    lines(folder/"key.jsonl",key)
    meta=dict(mode=mode,n=len(deck),distinct=sum(len(x["answers"]) for x in deck),
              arms=list(data),labels=labels,seed=42022,api=0,
              files={p.name:sha(p) for p in folder.glob("*.jsonl")},answers=sources,rubric=sha(RUBRIC))
    if with_start:meta["initial"]=aux
    dump(folder/"verified.json",meta)
    print(mode,tag,meta["n"],meta["distinct"])

def decode(code,image):
    assert re.fullmatch("[RCAODPUX][fmhtd]*",code) and len(code)==len(set(code)),code
    main=code[0]
    assert image or main!="X"
    error=main in "RCAO"
    assert main!="P" or "d" not in code
    f,m,h=(k in code for k in "fmh")
    unsupported=f or m or h
    assert not ("t" in code and (unsupported or error or main in "XU")),code
    return dict(code=code,main=main,error=error,progress=main=="P",uncertain=main in "UX",direct=main=="D" or "d" in code,
                flip=f,process=m,elsewhere=h,unsupported=unsupported,transfer="t" in code)

def grade_batch(text,deck,start):
    labels=[]
    for n,item in enumerate(text.strip().splitlines(),start):
        p=deck[n-1]
        codes,why=item.split(maxsplit=1)
        assert n==p["n"] and len(why.strip())>=4
        marks=[decode(t,p["image"]) for t in codes.split("/")]
        assert len(marks)==len(p["answers"]), (n,codes,len(p["answers"]))
        labels.append(dict(n=n,judgments=marks,why=why))
    assert labels
    return labels

def check(folder):
    v=read(folder/"verified.json")
    assert v["rubric"]==sha(RUBRIC)
    assert all(sha(folder/k)==h for k,h in v["files"].items())
    return v

def add(folder,first,text):
    assert not (folder/"lock.json").exists()
    v=check(folder)
    deck=rows(folder/"blind.jsonl")
    batch=grade_batch(text,deck,first)
    others={x["n"] for f in (folder/"batches").glob("*.jsonl") for x in rows(f)}
    assert all(1<=x["n"]<=v["n"] and x["n"] not in others for x in batch)
    lines(folder/"batches"/("%03d_%03d.jsonl"%(first,batch[-1]["n"])),batch)
    print("recorded",first,batch[-1]["n"],len(others)+len(batch),"/",v["n"])

def lock(folder):
    v=check(folder)
    marks=sorted((z for f in (folder/"batches").glob("*.jsonl") for z in rows(f)),key=lambda x:x["n"])
    assert [x["n"] for x in marks]==list(range(1,v["n"]+1))
    deck=rows(folder/"blind.jsonl")
    for x,m in zip(deck,marks,strict=True):
        assert len(x["answers"])==len(m["judgments"])
        assert all(decode(z["code"],x["image"])==z for z in m["judgments"])
    lines(folder/"marks.jsonl",marks)
    dump(folder/"lock.json",dict(verified=sha(folder/"verified.json"),marks=sha(folder/"marks.jsonl"),
        reader="Codex AI",n=len(marks),answers=v["distinct"],blinded=True,api=0))
    print("locked",v["n"],v["distinct"])

def recover(folder):
    v=check(folder)
    lk=read(folder/"lock.json")
    assert lk["verified"]==sha(folder/"verified.json") and lk["marks"]==sha(folder/"marks.jsonl")
    deck=rows(folder/"blind.jsonl")
    key=rows(folder/"key.jsonl")
    marks=rows(folder/"marks.jsonl")
    examples=rows(P/("dev.jsonl" if v["mode"]=="dev" else "fit.jsonl"))
    by={k:rows(folder/(k+".jsonl")) for k in v["arms"]}
    assert records(examples,by,v["seed"])==(deck,key)
    result={k:[None]*len(examples) for k in by}
    for p,z,m in zip(deck,key,marks,strict=True):
        assert p["n"]==z["n"]==m["n"]
        i=z["i"]
        for j,(text,arms,a) in enumerate(zip(p["answers"],z["arms"],m["judgments"],strict=True)):
            for k in arms:
                raw=by[k][i]
                assert raw["id"]==z["id"] and raw["text"]==text and result[k][i] is None
                result[k][i]=dict(i=i,id=z["id"],qid=qid(examples[i]),n=z["n"],answer=j,image=p["image"],
                    why=m["why"],reply=text,flags=raw.get("flags",{}),ntokens=raw["ntokens"],**a)
    assert all(len(z)==v["n"] and all(z) for z in result.values())
    return result

if __name__=="__main__":
    mode,tag,*args=sys.argv[1:]
    if mode in ("dev","devplus","exp"):
        hidden()
        package(tag,mode,args)
    elif mode=="lock":lock(R/tag)
    elif mode=="mark":add(R/tag,int(args[0]),sys.stdin.read())
    else:raise ValueError(mode)
