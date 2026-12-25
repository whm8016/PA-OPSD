"""Keep true absence, a wrong answer, a time conflict and a claim about it distinct."""
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
import hashlib
import re
import sys

from . import R, SRC, DK, DEV, read, rows, dump, lines, sha, hidden
from ..tutor_transfer20 import ROOT as TRANSFER,ARM
from ..tutor_readout20 import PINS, OFFICIAL, TOK, EOS, qid, header
from ..tutor_readout20.audit import verify as check_text
from ..tutor_readout20.history import inspect, scope
from ..study_cards.math_weight.chronology import check as clock
from ..tutor_harness20.design import tokenizer
from ..dk_teacher128.compare import bootstrap

JOBS={**ARM,"r0":R/"r0_fit01","r1":R/"r1_fit01","sft":TRANSFER/"initial01","history":DK/"joint01"}
CONTRASTS=[("b0","sft"),("b1","b0"),("r1","r0"),("b2","b1"),("b3","b1"),
           ("b4","b3"),("b5","b1"),("b8","b5"),("b6","b1"),("b7","b2"),
           ("mask","b0"),("mask","placebo"),("live","b0"),("always","b0"),
           ("live","always"),("select","b0"),("brief","b0"),("select","brief")]
KEYS=("first_right","first_inside","first_wrong","only_card_correct","outside","card_absent_expanded",
      "recoverable","never","same_only","only_wrong","praise_wrong","no_ref","silent","just","stale","week",
      "month","hit_stale","clean","cap","truncated","empty")
DOC=R/"历史复核补充.md"


def scan(x,y,u):
    check_text(y,x,tokenizer())
    ev=scope(x,u)
    v=inspect(x,ev,y)
    prev=clock(x,y["content"],u["history_info"])
    main=prev["first"]
    id0=v["refs"].get(main,{}).get("card_state","absent")
    assert (id0=="right")==prev["hit"]
    flags=dict(v["flags"])
    flags.update(card_absent_expanded=flags["outside"],outside=prev["outside"],
        first_right=bool(prev["hit"]),first_wrong=id0=="wrong",first_inside=id0!="absent",
        truncated=bool(y["tokens"]) and y["tokens"][-1] not in EOS)
    for k in ("silent","just","stale","week","month","hit_stale","clean"):
        flags[k]=bool(prev[k])
    assert all(isinstance(flags[k],bool) for k in KEYS)
    return dict(id=x["id"],qid=qid(x),prompt_time=header(x).split("时间: ")[-1].splitlines()[0],
                text=y["content"],ntokens=len(y["tokens"]),flags=flags,first=main,first_before=prev["before"],
                since=prev["full"],mentions=v["mentions"],refs=v["refs"],current=v["current_mentions"])


def verified(path):
    file=path/"result/responses.jsonl"
    ret=read(path/"returned.json")
    ok=read(path/"verified.json")
    assert ok.get("passed",True) and ret["exit"]==0 and ret["files"]["result/responses.jsonl"]==sha(file)
    assert sha(path/"payload/dev.jsonl")==PINS[DEV]
    assert rows(path/"payload/dev.jsonl")==rows(DEV)
    return rows(file),dict(user_file=sha(file),verified=sha(path/"verified.json"),returned=sha(path/"returned.json"))


def compare(data,names):
    out={}
    for a,b in CONTRASTS:
        if a not in names or b not in names:
            continue
        assert [x["id"] for x in data[a]]==[x["id"] for x in data[b]]
        qids=[x["qid"] for x in data[a]]
        by={}
        for k in data[a][0]["flags"].keys() & data[b][0]["flags"].keys():
            dif=[int(x["flags"][k])-int(y["flags"][k]) for x,y in zip(data[a],data[b],strict=True)]
            assert len(dif)==140
            by[k]=dict(n=len(dif),delta=sum(dif),increase=dif.count(1),decrease=dif.count(-1),
                       equal=dif.count(0),ci_pp=[t*100 for t in bootstrap(dif,qids)])
        out[a+"-"+b]=by
    return out


def make_deck(data):
    records={}
    mapping=[]
    for k,people in data.items():
        for i,x in enumerate(people):
            for m in x["mentions"]:
                if m["state"]!="wrong":
                    continue
                key=m["number"]
                sentence=m["sentence"].strip()
                facts=x["refs"][key]
                assert all(p["result"]=="错误" for p in facts["prior"]) and facts["prior"]
                tag=hashlib.sha256(repr((x["id"],key,sentence)).encode()).hexdigest()
                records[tag]=dict(key=tag,qid=x["qid"],num=key,sentence=sentence,prior=facts["prior"],same=facts["same"])
                mapping.append(dict(key=tag,id=x["id"],arm=k,i=i+1,start=m["start"]))
    lst=list(records.values())
    Random(42).shuffle(lst)
    return [dict(index=i+1,**t) for i,t in enumerate(lst)],mapping


def audit(dest,names):
    assert len(names)==len(set(names)) and set(names)<=set(JOBS)
    assert sha(OFFICIAL)==PINS[OFFICIAL] and sha(DEV)==PINS[DEV] and sha(TOK)==PINS[TOK]
    dev,full=rows(DEV),rows(OFFICIAL)
    assert len(dev)==len(full)==140
    stats={}
    data={}
    for k in names:
        replies,meta=verified(JOBS[k])
        group=[scan(x,y,u) for x,y,u in zip(dev,replies,full,strict=True)]
        lines(dest/(k+".jsonl"),group)
        stats[k]=dict(source=meta,n=len(group),means={key:sum(x["flags"][key] for x in group) for key in KEYS},
                     mean_tokens=sum(x["ntokens"] for x in group)/len(group))
        data[k]=group
        print(k,stats[k]["means"],flush=True)
    deck,mapping=make_deck(data)
    lines(dest/"review.jsonl",deck)
    lines(dest/"mapping.jsonl",mapping)
    dump(dest/"summary.json",dict(groups=stats,paired=compare(data,names),cases=len(deck),mentions=len(mapping)))
    print("blind cases",len(deck),"mentions",len(mapping),flush=True)


def rate(dest,source,filename):
    p=R/source
    old=read(p/"verified.json")
    assert all(sha(p/k)==v for k,v in old["files"].items())
    deck=rows(p/"review.jsonl")
    links=rows(p/"mapping.jsonl")
    records=(R/filename).read_text("utf-8-sig").splitlines()
    assert records[0]=="# "+sha(p/"review.jsonl")
    coded={}
    for t,s in zip(deck,records[1:],strict=True):
        idx,code,quote=s.split("\t")
        assert int(idx)==t["index"] and code in {"C","P","N","U"}
        assert quote.strip() and quote in t["sentence"]
        coded[t["key"]]=dict(code=code,quote=quote,**t)
    lines(dest/"labels.jsonl",coded.values())
    raw=read(p/"summary.json")
    groups={k:rows(p/(k+".jsonl")) for k in raw["groups"]}
    assignments=defaultdict(set)
    for u in links:
        x=groups[u["arm"]][u["i"]-1]
        assert x["id"]==u["id"] and x["flags"]["only_wrong"]
        assignments[(u["arm"],x["id"])].add(coded[u["key"]]["code"])
    total={}
    for k,ls in groups.items():
        for x in ls:
            flags=assignments[(k,x["id"])]
            assert bool(flags)==x["flags"]["only_wrong"]
            x["flags"].update(claim_wrong="C" in flags,unverified_praise="P" in flags,
                              risk=bool({"C","P"}&flags),neutral_wrong="N" in flags,unclear_wrong="U" in flags)
        total[k]={n:sum(x["flags"][n] for x in ls) for n in
                ("only_wrong","claim_wrong","unverified_praise","risk","neutral_wrong","unclear_wrong")}
        lines(dest/(k+".jsonl"),ls)
    dump(dest/"summary.json",dict(groups=total,paired=compare(groups,list(groups)),
        source=source,source_sha=sha(p/"verified.json"),review_sha=sha(R/filename),label_counts=dict(Counter(x["code"] for x in coded.values()))))
    print(total)


def main():
    hidden()
    cmd,tag,*args=sys.argv[1:]
    assert re.fullmatch("[a-z0-9_]+",tag)
    dest=R/tag
    dest.mkdir()
    if cmd=="audit":
        audit(dest,args)
    elif cmd=="rate":
        rate(dest,*args)
    else:raise ValueError(cmd)
    dump(dest/"verified.json",dict(api=0,gpu=0,steps=0,code=sha(Path(__file__)),rules=sha(DOC),
        cmd=cmd,args=args,files={f.name:sha(f) for f in dest.iterdir()}))


if __name__=="__main__":
    main()
