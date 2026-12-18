"""Join frozen reviewer judgements only after both blind batches are complete."""
import re
import numpy as np
from math import comb
from collections import Counter,defaultdict
from .common import data,dump,lines,checked,BASE
from .panel import ARMS
from . import SEED

BITS=("first","math_ok","fact_ok","grounded","action","complete")
FIELDS=(*BITS,"pass_all","allow_example","strict_question","allow_direction","strict_direction","has120",
        "mentions_total","uses_first","uses_last","correct_end","exact_fact","visible","precondition")

def read_keys():
    labels={}
    for i in (1,2):
        for s in (BASE/f"读稿0{i}.tsv").read_text(encoding="utf8").splitlines():
            num,bits,action,why=s.split(maxsplit=3)
            assert re.fullmatch("[01]{6}",bits) and int(num) not in labels
            labels[int(num)]=(bits,action,why)
    assert sorted(labels)==list(range(1,179))
    return labels

def join(first,rest,panel):
    notes=read_keys()
    samples={v["i"]:v for v in data.read_jsonl(checked(panel,"samples.jsonl"))}
    docs={}
    seen={}
    z=[]
    for stage in (first,rest):
        for r in data.read_jsonl(checked(stage,"blind.jsonl")):
            assert r["num"] not in docs
            docs[r["num"]]=r
        for m in data.read_jsonl(checked(stage,"mapping.jsonl")):
            n=m["num"]
            x=docs[n]
            p=samples[x["i"]]
            assert x["i"]==m["i"] and x["visible"]==p["results"] and p["prediction"]==m["prediction"]
            body=x["content"]
            bits,kind,why=notes[n]
            compact=re.sub(r"你做[对错]了","你做",body).replace(" ","")
            assert seen.setdefault(compact,bits)==bits
            ok=bits=="111111" and m["ended"]
            pre="含预设" in why
            example=bool(re.search(r"(?<!\d)120(?!\d)",body)) and x["q"]=="3817"
            assert not example or bits[-1]=="0"
            order=list(x["visible"])
            if m["order"]=="reverse":order.reverse()
            cited=[q for q in re.findall(r"\[(\d+)\]",body) if q!=x["q"]]
            lead=cited[0] if cited else None
            fact=re.search(r"\[(\d+)\]你做([对错])了",body)
            verified=bool(fact and fact[1] in x["visible"] and (fact[2]=="对")==bool(x["visible"][fact[1]]))
            assert m["ended"] or not ok
            z.append(dict(**m,q=x["q"],results=x["visible"],draft=body,reason=why,kind=kind,reader_bits=bits,
                **dict(zip(BITS,map(int,bits),strict=True)),pass_all=bool(ok),precondition=pre,strict_question=bool(ok and not pre),
                allow_example=bool(ok or (bits[:5]=="11111" and example and m["ended"])),
                allow_direction=bool(ok or n in (25,84,89,113,124,130,137)),strict_direction=bool(ok and n!=158),
                has120=example,mentions_total=bool(re.search("全班|总人数|加起来",body)) and x["q"]=="3261",
                ref=lead,uses_first=lead==order[0],uses_last=lead==order[-1],exact_fact=verified,
                visible=bool(cited and set(cited)<=set(order)),correct_end=m["ended"],
                changed=p["changed"],live3=p["live3_update"],own_hint=p["advice"],other_hint=p["swap"]))
    assert len(z)==184 and len({(r["i"],r["arm"],r["order"]) for r in z})==184
    assert set(notes)==set(docs)
    return z

def totals(z):
    return dict(n=len(z),**{f:sum(int(x[f]) for x in z) for f in FIELDS},reference=Counter(x["ref"] or "none" for x in z),
                actions=Counter(x["kind"] for x in z),by_i=[x["i"] for x in z if x["pass_all"]])

def compare(x,y):
    # Each comparison is within one order and one learner. Descriptive only (two target questions).
    indices=lambda r:{z["i"]:z for z in r}
    a,b=indices(x),indices(y)
    assert sorted(a)==sorted(b) and len(a)==len(x)==len(y)
    out={}
    for k in ("pass_all","math_ok","fact_ok","first","allow_example","strict_question","uses_first"):
        win=sorted(i for i in a if a[i][k]>b[i][k])
        loss=sorted(i for i in a if a[i][k]<b[i][k])
        count=len(win)+len(loss)
        p=min(1.,2*sum(comb(count,j) for j in range(min(len(win),len(loss))+1))/2**count)
        out[k]=dict(win=win,loss=loss,net=len(win)-len(loss),sign_p=p)
    out["identical"]=sum(a[i]["draft"]==b[i]["draft"] for i in a)
    out["ref_changed"]=sum(a[i]["ref"]!=b[i]["ref"] for i in a)
    return out

def run(out,first,rest,panel):
    z=join(first,rest,panel)
    lines(out/"paired.jsonl",z)
    result={}
    for group,subset in (("all",z),("3261",[r for r in z if r["q"]=="3261"]),
            ("3817",[r for r in z if r["q"]=="3817"]),("changed",[r for r in z if r["changed"]]),
            ("not_in_live3",[r for r in z if not r["live3"]]),("live3",[r for r in z if r["live3"]])):
        tt={}
        contrast={}
        arms={}
        for order in ("forward","reverse"):
            for a in ARMS:
                name=order+"_"+a
                arms[name]=[r for r in subset if r["arm"]==a and r["order"]==order]
                tt[name]=totals(arms[name])
            for a in ("raw","math","swap"):
                contrast[order+"_own-"+a]=compare(arms[order+"_own"],arms[order+"_"+a])
        for a in ARMS:contrast["reverse-forward_"+a]=compare(arms["reverse_"+a],arms["forward_"+a])
        result[group]=dict(totals=tt,contrasts=contrast)
        print(group,{k:t["pass_all"] for k,t in tt.items()})
    for c in ("forward","reverse"):
        a={r["i"]:r for r in z if not r["changed"] and r["order"]==c and r["arm"]=="own"}
        b={r["i"]:r for r in z if not r["changed"] and r["order"]==c and r["arm"]=="swap"}
        assert len(a)==len(b)==3 and all(a[i]["draft"]==b[i]["draft"] for i in a)
    dump(out/"results.json",result)
    dump(out/"settings.json",dict(tags=FIELDS,api=0,reader="Codex single masked review",keys={
        s:data.digest(BASE/s) for s in ("盲读表说明.md","判据复核.md","读稿01.tsv","读稿02.tsv","第一问约定.md")},n=len(z)))
