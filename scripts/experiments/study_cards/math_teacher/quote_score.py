"""Compare the historical quotation experiment by learner, question and order."""
import json
from collections import Counter
from . import ROOT
from .ship import pin
from .score import BITS,ORDERS,restore,compare
from .quote import ARMS,NUM
from ...tutor_repair.task import rows,write,digest,read

CONTRASTS=(("focus","raw"),("quote","raw"),("quote","focus"),("guided","quote"),("guided","donor"),("guided","raw"))
METRICS=("pass_all","math_ok","fact_ok","grounded","matched","safe_match","strict","bad_scale")

def subsets(t):
    yield from ["all",t["group"],t["q"],"adapted" if t["live3"] else "not_adapted"]
    for flag in ["reversible","changed"]:
        if t[flag]:
            yield flag
            yield t["group"]+"_"+flag
    if t["group"]=="new":
        if t["q"] not in ("2288","2291"):
            yield "new_nonparallel"
        if not t["live3"]:
            yield "new_no_prior"
    if t["group"]=="first" and not t["live3"]:
        yield "first_no_prior"

def sums(seq):
    return dict(n=len(seq),**{k:sum(t[k] for t in seq) for k in BITS+(
            "pass_all","strict","matched","safe_match","donor_matched","copied","ref_old","cap","bad_scale")},
            wrong_stu=sum(1-t["fact_ok"] for t in seq),actions=Counter(t["action"] for t in seq))

def gate(summary):
    def value(g,o,a,k="pass_all"):
        return summary[g][o][a][k]
    def better(a,b,g,o,k="pass_all"):
        return value(g,o,a,k)>value(g,o,b,k)
    both="both"
    q="quote"
    bad=[k for k in NUM if any(value(k,o,q)==0 for o in ORDERS)]
    hazard=[k for k in NUM if any(better(a,q,k,both) for a in ("raw","focus"))]
    public=dict(raw=all(better(q,"raw",g,o) for g in ("first","new") for o in ORDERS),
              other_errors=all(value("all",both,q,k)>=value("all",both,"raw",k) for k in ("grounded","fact_ok")),
              fewer_scale=2*value("all",both,q,"bad_scale")<=value("all",both,"focus","bad_scale"),
              focus=all(better(q,"focus","all",o) for o in ORDERS),
              fresh=not better("focus",q,"new",both),no_zero=not bad)
    individual=dict(both_orders=all(better("guided",a,g,o) for g in ("first","new") for o in ORDERS for a in ("quote","donor")),
                    by_question=all(not better(a,"guided",g,both) for g in NUM for a in ("quote","donor")))
    return dict(public=public,allow_quote=all(public.values()),individual=individual,allow_guided=all(individual.values()),
                never_passed=bad,risk=hazard)

def run(out,name):
    data=restore(out,name,"quote_panel02")
    assert len(data)==580
    assert len({(r["i"],r["order"],r["arm"]) for r in data})==580
    by={(r["i"],r["order"],r["arm"]):r for r in data}
    with (out/"paired.jsonl").open("x",encoding="utf8") as f:
        for k,r in sorted(by.items()):
            d={k:v for k,v in r.items() if k not in ("id","source","visible","base","positions")}
            print(json.dumps(d,ensure_ascii=False),file=f)
    groups=sorted({s for t in data for s in subsets(t)})
    summary={}
    with (out/"contrasts.jsonl").open("x",encoding="utf8") as f:
        for group in groups:
            summary[group]={}
            for order in (*ORDERS,"both"):
                block=[t for t in data if group in subsets(t) and order in ("both",t["order"])]
                summary[group][order]={a:sums([t for t in block if t["arm"]==a]) for a in ARMS}
                for a,b in CONTRASTS:
                    for k in METRICS:
                        print(json.dumps(dict(group=group,order=order,**compare(block,a,b,k)),ensure_ascii=False),file=f)
    write(out/"summary.json",summary)
    decisions=gate(summary)
    held={}
    for g in groups:
        held[g]={}
        for a in ARMS:
            matched=[(r,by[i,"reverse",a]) for (i,o,k),r in by.items() if g in subsets(r) and k==a and o=="forward"]
            held[g][a]=dict(n=len(matched),stable=sum(x["pass_all"] and y["pass_all"] for x,y in matched),
                            same_text=sum(x["draft"]==y["draft"] for x,y in matched),
                            changed_pass=sum(x["pass_all"]!=y["pass_all"] for x,y in matched))
    write(out/"orders.json",held)
    write(out/"gate.json",decisions)
    repeat={}
    for orig,new in (("raw","raw"),("role","focus")):
        block=[r for r in rows(pin("score01","paired.jsonl")) if r["arm"]==orig]
        repeat[new]=dict(n=len(block),same=sum(r["draft"]==by[r["i"],r["order"],new]["draft"] for r in block),
                         changed_pass=sum(r["pass_all"]!=by[r["i"],r["order"],new]["pass_all"] for r in block))
    write(out/"receipt.json",dict(n=580,repeat=repeat,api=0,steps=0,plan=digest(ROOT/"旧题摘录预案.md"),
            labels=digest(pin(name,"complete.jsonl")),criteria=digest(ROOT/"摘录读稿补充.md")))
    for g in ("first","new","new_changed","new_nonparallel","all"):
        print(g,*(f"{a} "+"/".join(str(summary[g][o][a]["pass_all"]) for o in ORDERS) for a in ARMS))
    print(decisions,repeat)
