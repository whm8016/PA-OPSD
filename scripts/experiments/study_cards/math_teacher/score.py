"""Restore all original rows to the two paired experiments, without changing failed drafts."""
from collections import Counter
from math import comb
import re
from . import ROOT
from .ship import pin
from .blind import key
from .prepare import ARMS
from .refresh import REVISED
from ...tutor_repair.task import read, rows, write, add, digest
from ..math_state.panel import FIRST

BITS=("first","math_ok","fact_ok","grounded","action_ok","complete")
ORDERS=("forward","reverse")
PAIRS=(("guard","raw"),("role","raw"),("role","guard"),("own","raw"),("own","role"),
       ("own","swap"),("repeat","own"),("checked","role"),("checked","guard"),
       ("checked","raw"),("personal","repeat"),("personal","unrelated"),("personal","checked"),
       ("personal","switched"),("unrelated","repeat"))
SUBS=("all","changed","fresh19","other14","3261","3817","3816","3815","live3","pilot4")

def filters(r):
    return ("all",r["q"],r["anchor"],"pilot4" if r["i"] in FIRST else "fresh19",
            "live3" if r["live3"] else "other14","changed" if r["changed"] else "unchanged")


def sign(w,l):
    n=w+l
    return min(1.,2*sum(comb(n,i) for i in range(min(w,l)+1))/(2**n))


def compare(data,a,b,metric="pass_all"):
    def index(arm):
        records=[(r["i"],r["order"],r) for r in data if r["arm"]==arm]
        keyed={(i,o):t for i,o,t in records}
        assert len(keyed)==len(records)
        return keyed
    left,right=index(a),index(b)
    assert left.keys()==right.keys() and left
    won,lost,tied=[],[],[]
    eq=0
    for k,x in left.items():
        y=right[k]
        assert all(x[t]==y[t] for t in ("prediction","q","own","anchor","results"))
        eq+=x["draft"]==y["draft"]
        (won if x[metric]>y[metric] else lost if x[metric]<y[metric] else tied).append(list(k))
    # Two orders are repeated measurements. Never use an independent binomial p for their sum.
    p=None if len({o for i,o in left})>1 else sign(len(won),len(lost))
    return dict(a=a,b=b,metric=metric,n=len(left),A=sum(t[metric] for t in left.values()),
                B=sum(t[metric] for t in right.values()),W=len(won),L=len(lost),T=len(tied),
                win=won,loss=lost,p=p,same_text=eq)


def restore(out,name,panel):
    checks=read(pin(name,"check.json"))
    assert not checks["similar_diff"]
    blind=checks["parent"]
    papers=rows(pin(name,"complete.jsonl"))
    links=rows(pin(blind,"key.jsonl"))
    verify=read(pin(blind,"receipt.json"))["cases"]
    arms=read(pin(panel,"manifest.json"))["arms"]
    want={r["i"]:r for r in rows(pin(panel,"rows.jsonl"))}
    original=[r for v in verify for r in rows(pin(v,"paired.jsonl"))]
    index={(r["i"],r["arm"],r["order"]):r for r in original}
    assert len(index)==len(original)==len(want)*len(arms)*len(ORDERS)
    assert (len(want),len(index)) in ((23,230),(58,580))
    result=[]
    for p,k in zip(papers,links,strict=True):
        assert p["num"]==k["num"]
        for ref in k["links"]:
            i=ref["i"]
            r=index.pop((i,ref["arm"],ref["order"]))
            assert key(r["q"],r["content"],r["results"])==key(p["q"],p["draft"],p["visible"])
            assert p["ended"]==r["ended"] and r["arm"] in arms
            base=want[i]
            assert r["results"]==base["results"] and r["q"]==base["q"]
            s=p["draft"]
            passed=p["bits"]=="111111"
            fact_strict=bool(re.search(r"当时.{0,7}怎[么样]|当时.{0,7}如何",s))
            ratio_strict="十分之一" in s or "1/10" in s
            row=dict(base,arm=r["arm"],order=r["order"],prediction=r["prediction"],n=r["n"],
                     judge=name,**p,**dict(zip(BITS,map(int,p["bits"]),strict=True)),
                     pass_all=int(passed),strict=int(passed and not fact_strict and not ratio_strict),
                     ask_old=fact_strict,gave_reverse=ratio_strict,
                     matched=int(p["action"]==base["own"]),donor_matched=int(p["action"]==base["swap"]),
                     safe_match=int(passed and p["action"]==base["own"]),
                     ref_old=int("["+base["anchor"]+"]" in s),cap=int(not p["ended"]),
                     bad_scale=int("[3816]" in s and bool(re.search(r"差[^。，！\n？]{0,13}原来的(?:10|十)倍",s.split("这次")[0]))),
                     bad_sum=int("27+2x-3" in s.replace(" ","")))
            if "excerpt" in base:
                row.update(copied=int(s.startswith(base["excerpt"])))
            result.append(row)
    assert not index
    for i in want:
        for o in ORDERS:
            assert {r["arm"] for r in result if r["i"]==i and r["order"]==o}==set(arms)
    return result


def run(out,first,second):
    data=restore(out,first,"panel01")+restore(out,second,"feedback01")
    assert len(data)==460 and len({(r["i"],r["order"],r["arm"]) for r in data})==460
    for r in sorted(data,key=lambda r:(r["i"],r["order"],r["arm"])):
        add(out/"paired.jsonl",r)
    arms=ARMS+REVISED
    keys=BITS+("pass_all","strict","matched","donor_matched","safe_match","bad_scale","bad_sum","ref_old","cap")
    summary={}
    for sub in SUBS:
        summary[sub]={}
        for o in (*ORDERS,"both"):
            group=[r for r in data if (o=="both" or r["order"]==o) and sub in filters(r)]
            assert len(group)>0
            fmt={}
            for arm in arms:
                v=[r for r in group if r["arm"]==arm]
                fmt[arm]=dict(n=len(v),**{k:sum(t[k] for t in v) for k in keys},
                              wrong_stu=sum(1-t["fact_ok"] for t in v),actions=Counter(t["action"] for t in v))
            summary[sub][o]=fmt
            for a,b in PAIRS:
                for metric in ("pass_all","matched","safe_match","strict","bad_scale","math_ok","fact_ok"):
                    add(out/"contrasts.jsonl",dict(sub=sub,order=o,**compare(group,a,b,metric)))
    write(out/"summary.json",summary)
    write(out/"receipt.json",dict(api=0,steps=0,people=23,original=len(data),orders=2,arms=arms,pilot=sorted(FIRST),
          labels=[digest(pin(n,"complete.jsonl")) for n in (first,second)],
          caution="Repeated orders. Local review only. No official judge. No test data."))
    for arm in arms:
        print(arm,*(tuple(summary["all"][o][arm][k] for k in ("pass_all","matched","bad_scale","wrong_stu")) for o in ORDERS),
              *(summary[q]["both"][arm]["pass_all"] for q in ("3261","3817","fresh19")))
