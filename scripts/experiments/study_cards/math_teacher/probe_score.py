"""Read unassisted draft tokens, differentiate natural and imposed evaluation prefixes."""
from collections import defaultdict
import re,math,statistics
from tokenizers import Tokenizer
from . import ROOT
from .ship import pin
from .support import validate
from .routes import verify_fixed
from ..math_state.panel import TOKENIZER
from ...tutor_repair.task import read,write,digest,rows,add
ARMS=("raw","focus","quote","guided","donor")
TRACES=(*ARMS[1:],"g_to_d","d_to_g")

def avg(x):
    v=[f for f in x if f is not None]
    return statistics.mean(v) if v else None

def trace(z,k):
    v=z["kl"];n=len(v)
    effort=[x*x for x in z["grad"]]
    total=sum(effort)
    importance=[x*y for x,y in zip(v,z["weight"])]
    assert math.isclose(sum(importance),z["loss"],abs_tol=1e-5)
    return dict(weighted=z["loss"],unweighted=avg(v),rms=math.sqrt(total),first8=sum(importance[:8]),
          first8_share=sum(importance[:8])/sum(importance) if total and sum(importance)>1e-8 else None,
          first_sentence=sum(importance[:k]),later=sum(importance[k:]),first_n=k,
          kl_first=avg(v[:k]),kl_later=avg(v[k:]),teacher_entropy=avg(z["t_H"]),student_entropy=avg(z["s_H"]),
          delta_on_sample=avg([b-a for a,b in zip(z["s_logp"],z["t_logp"])]),
          changed_argmax=avg([int(s!=t) for s,t in zip(z["s_top"],z["t_top"])]),
          grad_nonzero=sum(x>0 for x in z["grad"]),grad_early_frac=sum(effort[:8])/total if total else None)

def compare(v,a):
    return dict(n=len(v),better=sum(y>x for x,y in zip(a,v)),worse=sum(y<x for x,y in zip(a,v)),
               tie=sum(x==y for x,y in zip(a,v)),positive=sum(x>0 for x in v),zero=sum(x==0 for x in v),
               mean=avg(v),delta=avg([y-x for x,y in zip(a,v)]))

def summary(group):
    out=dict(n=len(group),tokens=sum(r["tokens"] for r in group),ended=sum(r["ended"] for r in group),
             empty=sum(r["empty"] for r in group),trace={},check={})
    for a in TRACES:
        scores=[r["trace"][a] for r in group if r["trace"]]
        out["trace"][a]={k:avg([s[k] for s in scores]) for k in scores[0]} if scores else {}
    for k in ("history","current"):
        z={a:[r["check"][k][a] for r in group] for a in ARMS}
        out["check"][k]={a:compare(z[a],z["raw"]) for a in ARMS}
        out["check"][k]["guided_vs_donor"]=compare(z["guided"],z["donor"])
        out["check"][k]["quote_vs_focus"]=compare(z["quote"],z["focus"])
    return out

def run(out,pilot,rest):
    panel={r["i"]:r for r in rows(pin("quote_panel02","rows.jsonl"))}
    tok=Tokenizer.from_file(str(TOKENIZER))
    data=[];source={};fixed=None
    for proof in (pilot,rest):
        c=read(pin(proof,"verified.json"))
        if fixed is None:fixed=c["protocol"]
        assert c["protocol"]==fixed
        _,r,spec,cfg,done=validate(c["name"])
        assert c["sha"]==digest(r/"raw.jsonl")
        source[proof]=digest(pin(proof,"verified.json"))
        for d in rows(r/"raw.jsonl"):
            m=panel.pop(d["i"])
            y=d["tokens"]
            k=next((j for j in range(1,len(y)+1) if re.search("[。？！!?]|\\n",tok.decode(y[:j]))),len(y))
            row={f:m[f] for f in ("i","q","anchor","changed","own","swap","reversible","prediction","group","live3")}
            row.update(tokens=len(y),ended=d["ended"],empty=not d["content"].strip(),content=d["content"],cut=k,
               check={k:{a:x["diff"] for a,x in v["logits"].items()} for k,v in d["check"].items()},
               trace={a:trace(z,k) for a,z in d["trace"].items()})
            if not row["changed"]:
                assert all(t["guided"]==t["donor"] for t in row["check"].values())
            add(out/"samples.jsonl",row)
            data.append(row)
    assert not panel and len(data)==58
    diagnosis=verify_fixed(out,data)
    groups=defaultdict(list)
    for r in data:
        for g in ["all",r["q"],r["group"],"changed" if r["changed"] else "equal",
                  r["group"]+("_changed" if r["changed"] else "_equal"),"anchor_"+r["anchor"],
                  "adapted" if r["live3"] else "not_adapted"]:
            groups[g].append(r)
    result={g:summary(rows_) for g,rows_ in groups.items()}
    write(out/"report.json",dict(source=source,api=0,steps=0,diagnosis=diagnosis,groups=result))
    print("n,tokens,ended",*[result["all"][k] for k in ("n","tokens","ended")])
    for g in ["all","changed","equal","new_changed"]:
        s=result[g]
        print(g,s["n"],[round(s["trace"][a]["weighted"],6) for a in TRACES],s["check"]["current"]["guided_vs_donor"])
