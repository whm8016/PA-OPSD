"""Read accepted teaching text separately from its actual loss mask and from retrieval availability."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import re,sys
from . import O,R,P,hidden,read,rows,lines,dump,sha,qid,card,header,ARMS
from .panel import get_plan
from .edit import decode
from .decisions import audit

SPEC=R/"改稿中的旧题.md"
G=O/"grounded42_20261220_r1"
D=R/"demoaudit01"
CODE=Path(__file__)

def when(x):
    return datetime.fromisoformat(x.split("时间: ")[1].splitlines()[0])

def visible():
    g=G/"longv01"
    v=read(g/"verified.json")
    assert sha(g/"verified.json")=="79e81c9ea23582a3c7bffd20999fde6192c606fdbf295b4ec9373119264384b8"
    assert sha(g/"inspected.jsonl")==v["inspected"] and sha(G/"long01/summary.json")==v["source"]
    z=G/"rawce_fit01"
    assert sha(z/"verified.json")=="786a6bacb84647daa64126b857143906503a90f5a25a508e551a351f06bdb35c"
    assert read(z/"verified.json")["bind"]==sha(z/"payload/bind.json")
    assert sha(z/"payload/fit.jsonl")==read(z/"payload/bind.json")["sha"]["fit.jsonl"]
    signs=read(D/"verified.json")
    assert signs["raw"]==sha(D/"targets.jsonl") and signs["audit"]==sha(R/signs["source"]/"lock.json")
    raw=rows(z/"payload/fit.jsonl")
    fit=rows(P/"fit.jsonl")
    assert [x["id"] for x in fit]==get_plan()["fit"]
    selected=[x for x in rows(g/"inspected.jsonl") if x["method"]=="math_card"]
    picks={x["i"]-1:x for x in selected}
    assert len(selected)==len(picks)==128
    pool=[]
    for i,(x,y,m) in enumerate(zip(fit,raw,rows(D/"targets.jsonl"),strict=True)):
        assert x["id"]==y["id"]==m["id"] and m["i"]==i
        assert x["public"]==y["public"] and x["prediction"]==y["prediction"] and y["content"]==m["reply"]
        old=picks[i]
        assert old["q"]==qid(x) and old["oncard"]
        match=[z for z in card(x)["可引用历史"] if z.startswith("["+old["old"]+"]") and
            (z[-2:]=="正确")==old["correct"] and datetime.fromisoformat(old["time"])==when(z)]
        assert len(match)==1 and when(match[0])<when(header(x)) and old["old"]!=qid(x)
        pool.append(dict(i=i,q=qid(x),id=x["id"],old=old["old"],when=old["time"],right=old["correct"],
           direct=old["mark"]=="2",mark=old["mark"],reason=old["reason"],backup_code=m["code"],backup_transfer=m["transfer"]))
    assert sum(x["direct"] for x in pool)==72 and sum(x["backup_transfer"] for x in pool)==23
    return pool

def prepare(dest,tag):
    job=R/tag
    assert re.fullmatch(r"(ce|mix|kl)_fit\d+",tag)
    k=tag.split("_")[0]
    dest.mkdir()
    people=visible()
    rows_out=[]
    backups=rows(D/"targets.jsonl")
    for p,x,z,m in zip(people,audit(job),rows(job/"result/rollouts.jsonl"),rows(job/"payload/fit.jsonl"),strict=True):
        assert z["id"]==p["id"]==m["id"] and p["i"]==x["i"] and z["accepted"]==x["accepted"]
        assert m["content"]==backups[p["i"]]["reply"]
        t=dict(**p,accepted=x["accepted"],category=x["verdict"],key=x["key"],ce=x["ce"],kl=x["kl"])
        if t["accepted"]:
            s=z["k"]
            a=decode(z["tokens"][:s]);b=decode(z["gold"])
            assert b.startswith(a) and z["tokens"][:s]==z["gold"][:s] and z["tokens"][s]!=z["gold"][s]
            t.update(k=s,before=a,full=b,new=b[len(a):],token=decode([z["gold"][s]]),gold=z["gold"])
        rows_out.append(t)
    lines(dest/"inputs.jsonl",rows_out)
    count=sum(x["accepted"] for x in rows_out)
    assert count==read(job/"verified.json")["accepted"]
    dump(dest/"frozen.json",dict(tag=tag,k=k,verified=sha(job/"verified.json"),n=len(rows_out),changed=count,
        path=sha(dest/"inputs.jsonl"),code=sha(CODE),criteria=sha(SPEC),api=0))
    print(k,len(rows_out),count)

def load(dest):
    cfg=read(dest/"frozen.json")
    assert cfg["code"]==sha(CODE) and cfg["criteria"]==sha(SPEC) and cfg["verified"]==sha(R/cfg["tag"]/"verified.json")
    assert cfg["path"]==sha(dest/"inputs.jsonl")
    return cfg,rows(dest/"inputs.jsonl")

def mark(dest,labels):
    cfg,data=load(dest)
    keep={x["i"]:x for x in data if x["accepted"]}
    fit=rows(P/"fit.jsonl")
    verdict={}
    for ln in labels.strip().splitlines():
        z=re.fullmatch(r"(\d+)([THNR]) (.{5,})",ln)
        assert z,ln
        i=int(z[1]);x=keep[i];assert i not in verdict
        m=dict(i=i,key=x["key"],code=z[2],why=z[3])
        if z[2]=="T":
            old,words,action,reason=z[3].split("|")
            assert any(h.startswith("["+old+"]") for h in card(fit[i])["可引用历史"])
            assert all(len(v)>=2 and x["full"].count(v)==1 for v in (words,action))
            pos=[(x["full"].index(v),x["full"].index(v)+len(v)) for v in (words,action)]
            start=len(x["before"])
            edge=len(decode(x["gold"][:x["k"]+1]))
            valid="\ufffd" not in x["token"]
            m.update(old=old,selected=old==x["old"],relation=words,application=action,why=reason,
                     spans=pos,after=any(b>start for a,b in pos),
                     at_k=valid and any(a<edge and b>start for a,b in pos),intact=valid)
        verdict[i]=m
    assert set(verdict)==set(keep),set(keep)-verdict.keys()
    lines(dest/"notes.jsonl",list(verdict.values()))
    dump(dest/"verified.json",dict(source=sha(dest/"frozen.json"),notes=sha(dest/"notes.jsonl"),
        n=cfg["n"],reader="Codex AI",blind=False,changed=len(verdict),api=0))
    print(cfg["k"],len(verdict),Counter(m["code"] for m in verdict.values()))

def summarize(dest,tags):
    dest.mkdir()
    inputs={};counts={};signed={}
    for tag in tags:
        d=R/tag
        v=read(d/"verified.json")
        assert v["source"]==sha(d/"frozen.json") and v["notes"]==sha(d/"notes.jsonl")
        cfg,ls=load(d)
        k=cfg["k"];assert k not in counts
        inputs[tag]=sha(d/"verified.json")
        notes={j["i"]:j for j in rows(d/"notes.jsonl")}
        for x in ls:
            assert (x["i"] in notes)==x["accepted"]
            if x["accepted"]:
                z=notes[x["i"]]
                assert z["key"]==x["key"] and signed.setdefault(z["key"],z["code"])==z["code"]
                x.update(note=z)
        def part(g):
            a=[t for t in g if t["accepted"]]
            b=[t for t in g if not t["accepted"]]
            t=[u["note"] for u in a if u["note"]["code"]=="T"]
            return dict(n=len(g),accepted=len(a),codes=dict(Counter(u["note"]["code"] for u in a)),transfer=len(t),
              selected=sum(z["selected"] for z in t),after=sum(z["after"] for z in t),at_k=sum(z["at_k"] for z in t),
              old_transfer=sum(u["backup_transfer"] for u in g),on_replaced=sum(u["backup_transfer"] for u in a),
              fallback_ce_transfer=sum(u["backup_transfer"] and bool(u["ce"]) for u in b),
              ce_new_link=sum(z["after"] for z in t) if k!="kl" else 0,
              ce_direct_at_k=sum(z["at_k"] for z in t) if k!="kl" else 0,
              kl_branch_at_k=sum(z["at_k"] for z in t) if k!="ce" else 0)
        counts[k]=dict(all=part(ls),direct=part([z for z in ls if z["direct"]]),
                       other=part([z for z in ls if not z["direct"]]))
        lines(dest/(k+".jsonl"),ls)
    assert set(counts)==set(ARMS)
    dump(dest/"verified.json",dict(inputs=inputs,counts=counts,files={k:sha(dest/(k+".jsonl")) for k in counts},
         blind=False,api=0,steps=0))
    print({k:v["all"] for k,v in counts.items()})

if __name__=="__main__":
    mode,tag,*args=sys.argv[1:]
    assert tag.isalnum()
    if mode=="mark":mark(R/tag,sys.stdin.read())
    else:
        hidden()
        if mode=="prepare":prepare(R/tag,args[0])
        elif mode=="summary":summarize(R/tag,args)
        else:raise ValueError(mode)
