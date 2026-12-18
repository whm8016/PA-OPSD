"""Recompute alternative weights on saved token distributions and audit leakage choices.
No new predictions, optimization, parameter gradients, selection or changes to the decision rule.
"""
import math,re
from statistics import mean,median
from collections import Counter,defaultdict
from .ship import pin
from .support import validate
from .quote_score import gate,sums,subsets,ARMS,NUM
from .score import ORDERS
from .probe_score import TRACES
from ...tutor_repair.task import read,rows,add,write,digest

def ratio(v,k):
    total=sum(v)
    return sum(v[:k])/total if total>1.e-8 else None

def measure(z,k):
    a=z["kl"]
    g=z["grad"]
    w=z["weight"]
    n=len(a)
    assert len(w)==len(g)==n and 0<k<=n and all(x>0 for x in w)
    b=[t*u for t,u in zip(a,w,strict=True)]
    assert math.isclose(sum(b),z["loss"],abs_tol=1e-5)
    assert all(abs(x-(3 if j<8 else 1)/(n+2*min(8,n)))<1e-6 for j,x in enumerate(w))
    eq=[(x/y/n)**2 for x,y in zip(g,w,strict=True)]
    wt=[x*x for x in g]
    probs=[int(x!=y) for x,y in zip(z["s_top"],z["t_top"],strict=True)]
    return dict(equal_kl=mean(a),current_kl=sum(b),equal_kl8=ratio(a,8),current_kl8=ratio(b,8),
            equal_grad8=ratio(eq,8),current_grad8=ratio(wt,8),equal_kl1st=ratio(a,k),current_kl1st=ratio(b,k),
            equal_grad1st=ratio(eq,k),current_grad1st=ratio(wt,k),
            first8_top=sum(probs[:8]),later_top=sum(probs[8:]),after_first_top=sum(probs[k:]))

def relax(t):
    if t["bits"]!="111110" or not t["ended"]:return None
    s=re.sub(r"\s+", "",t["draft"])
    if t["q"]=="3817" and "缩小了10倍" in s and not any(v in s for v in ("120","134")):
        assert "明示减数缩小十倍" in t["why"]
        return "reverse"
    if t["q"]=="1120" and re.search("被除数(?:=除数×4[+]8|就是除数的4倍再多8)",s):
        assert "403" not in s and "324" not in s
        return "equivalent"
    return None

def decision(data,mode):
    groups=("all","first","new",*NUM)
    details={}
    for g in groups:
        details[g]={}
        for order in (*ORDERS,"both"):
            block=[t for t in data if g in subsets(t) and order in ("both",t["order"])]
            details[g][order]={}
            for a in ARMS:
                state=[t for t in block if t["arm"]==a]
                summary=sums(state)
                summary["pass_all"]=sum(t[mode] for t in state)
                details[g][order][a]=summary
    return dict(gate=gate(details),by_group={g:{o:{a:d["pass_all"] for a,d in summary.items()}
              for o,summary in orders.items()} for g,orders in details.items()})

def run(out,quote,probe):
    v=rows(pin(quote,"paired.jsonl"))
    doc=read(pin(probe,"report.json"))
    cases={t["i"]:t for t in rows(pin(probe,"samples.jsonl"))}
    assert len(v)==580 and len(cases)==58
    released=defaultdict(set)
    for t in v:
        why=relax(t)
        t["relaxed"]=int(t["pass_all"] or bool(why))
        t["reverse_only"]=int(t["pass_all"] or why=="reverse")
        t["equiv_only"]=int(t["pass_all"] or why=="equivalent")
        if why:
            released[why].add(t["num"])
            add(out/"modified.jsonl",dict(reason=why,**{i:t[i] for i in ("num","q","draft","i","arm","order","bits")}))
    assert released["reverse"]=={41,232,350} and released["equivalent"]=={82,94,108,137,144,165,174,203,234,239,280,288,310,371}
    decisions={mode:decision(v,mode) for mode in ("pass_all","strict","reverse_only","equiv_only","relaxed")}
    assert decisions["pass_all"]["gate"]==read(pin(quote,"gate.json"))
    write(out/"decisions.json",decisions)
    groups=defaultdict(list)
    for check,h in doc["source"].items():
        assert h==digest(pin(check,"verified.json"))
        cert=read(pin(check,"verified.json"))
        _,r,*_=validate(cert["name"])
        assert digest(r/"raw.jsonl")==cert["sha"]
        for t in rows(r/"raw.jsonl"):
            x=cases.pop(t["i"])
            assert x["q"]==t["q"] and t["content"]==x["content"] and x["tokens"]==len(t["tokens"])
            m={a:measure(t["trace"][a],x["cut"]) for a in TRACES}
            for a,z in m.items():
                assert math.isclose(z["current_kl"],x["trace"][a]["weighted"],abs_tol=1e-5)
                if z["current_grad8"] is not None:
                    assert math.isclose(z["current_grad8"],x["trace"][a]["grad_early_frac"],abs_tol=1e-5)
            add(out/"samples.jsonl",dict(i=x["i"],q=x["q"],n=x["tokens"],cut=x["cut"],stats=m))
            for k in ("all",x["q"],"changed" if x["changed"] else "equal"):groups[k].append(m)
    assert not cases
    summary={}
    for k,b in groups.items():
        summary[k]={}
        for a in TRACES:
            f={}
            for metric in b[0][a]:
                u=[p[a][metric] for p in b if p[a][metric] is not None]
                f[metric]=dict(n=len(u),mean=mean(u) if u else None,median=median(u) if u else None)
            summary[k][a]=f
    write(out/"trace.json",summary)
    write(out/"receipt.json",dict(quote=digest(pin(quote,"paired.jsonl")),probe=digest(pin(probe,"report.json")),api=0,
        steps=0,people=58,gens=580,changed=Counter(relax(t) or "unchanged" for t in v)))
    print({k:round(z["mean"],5) for k,z in summary["all"]["quote"].items()})
    print({k:v["by_group"]["all"]["forward"] for k,v in decisions.items()})
    print("allowed",[(k,z["gate"]["allow_quote"],z["gate"]["allow_guided"]) for k,z in decisions.items()])
