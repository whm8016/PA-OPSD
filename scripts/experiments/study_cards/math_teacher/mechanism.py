"""Build a local, fixed six-person mechanism panel, no diagnostics or keys on the GPU."""
from collections import Counter
import random
from tokenizers import Tokenizer
from . import ROOT
from .support import start,bind,keyed
from .ship import pin,launch,collect,PY,MODEL,ADAPTER
from ..math_state.panel import TOKENIZER,encode
from ...tutor_repair.task import read,write,digest,rows,add,facts,split
TRAIN=(50,99,231,247,271,302)
WORKERS=("gpu_shared.py","mechanism_worker.py","deploy.py")

def chosen():
    name="quote_score01"
    data=rows(pin(name,"paired.jsonl"))
    decision=read(pin(name,"gate.json"))
    replay=read(pin("feature_score01","results.json"))
    assert not replay["supported"] and not decision["allow_quote"] and not decision["allow_guided"]
    safe={r["i"]:r for r in data if r["arm"]=="quote" and r["q"] not in decision["risk"] and r["reversible"] and
            r["order"]=="forward" and all(x["strict"] and x["ended"] for x in data if x["i"]==r["i"] and x["arm"]=="quote")}
    assert tuple(sorted(safe))==TRAIN and Counter(t["q"] for t in safe.values())=={"2291":4,"1101":2}
    return safe

def schedule(seed,gen,test=False):
    if test:return [dict(ids=[99,50],seed=seed)]
    rng=random.Random(100000*gen+seed)
    out=[]
    for epoch in range(2):
        order=list(TRAIN)
        rng.shuffle(order)
        for j in range(0,6,2):
            out.append(dict(ids=order[j:j+2],seed=100000*gen+seed*100+len(out)))
    return out

def public(x,r,tok):
    assert split(x)[0]==r["source"] and x["prediction"]==r["prediction"]
    q,y,n=facts(x)
    assert q==r["q"] and dict.fromkeys(y,1)|dict.fromkeys(n,0)==r["results"]
    assert encode(tok,x["public"])==x["prompt"]
    assert "备课" not in str(x["public"])
    return dict(i=x["i"],q=q,public=x["public"],prompt=x["prompt"],prediction=x["prediction"])

def grounded(out,p,safe,meta):
    tok=Tokenizer.from_file(str(TOKENIZER))
    tasks=keyed("quote_panel02")
    roster={t["i"]:t for t in rows(pin("quote_panel02","rows.jsonl"))}
    assert len(roster)==len({r["id"] for r in roster.values()})==58
    for i in sorted(roster):
        r=roster[i]
        x=public(tasks[i]["raw"],r,tok)
        add(out/"samples.jsonl",dict(i=i,q=r["q"],train=i in safe,live3=r["live3"],anchor=r["anchor"]))
        if i not in safe:
            continue
        t=tasks[i]["quote"]
        assert split(t)[:2]==split(tasks[i]["raw"])[:2] and "第二句的任务" not in str(t["public"])
        assert r["excerpt"] in str(t["public"]) and t["prompt"]==encode(tok,t["public"])
        assert safe[i]["draft"].startswith(r["excerpt"]) and safe[i]["i"]==i
        truth=tok.encode(safe[i]["draft"],add_special_tokens=False).ids+[151645]
        assert tok.decode(truth)==safe[i]["draft"]
        assert len(truth)<=193
        add(p/"training.jsonl",dict(**x,teacher=t["public"],teacher_ids=t["prompt"],example=safe[i]["draft"],target=truth))
    return dict(**meta,source=digest(pin("quote_score01","paired.jsonl")),plan=digest(ROOT/"小样本机制验证.md"),
         selected=list(TRAIN),examples=digest(p/"training.jsonl"),lr=5e-5,batch=2,cap=192,wd=0,clip=1.,
         ce=.5,workers={name:digest(p/name) for name in (*WORKERS,"lib.py")})

def run(out,stage,proof=None,source=None,feedback=None):
    assert stage in ("short","g1","g2")
    safe=chosen()
    p,meta=start(out,"quote_panel02","access01",WORKERS)
    protocol=grounded(out,p,safe,meta)
    write(out/"protocol.json",protocol)
    short=stage=="short"
    if not short:
        receipt=read(pin(proof,"verified.json"))
        assert receipt["stage"]=="short" and receipt["protocol"]==protocol and receipt["steps"]==1
    gen=2 if stage=="g2" else 1
    seeds=[42] if short else [42,314]
    orders={str(k):schedule(k,gen,short) for k in seeds}
    variants=["live"] if short else ["ce","fixed","live"]
    parents={}
    feedback_record=None
    if gen==2:
        previous=read(pin(source,"verified.json"))
        assert previous["stage"]=="g1" and previous["protocol"]==protocol
        parents=previous["checkpoints"]
        if feedback:
            notes=read(pin(feedback,"memory.json"))
            assert notes["source"]==source and notes["plan"]==protocol["plan"]
            variants+=["sham","updated"]
            write(p/"notes.json",notes["texts"])
            feedback_record=digest(pin(feedback,"memory.json"))
    spec=dict(protocol,stage=stage,orders=orders,variants=variants,parents=parents,feedback=feedback_record)
    write(out/"schedule.json",spec)
    bind(out,spec)
    limit=1100 if short else 7800
    dest=launch(out,p,f"{PY} -u mechanism_worker.py {MODEL} {ADAPTER}",limit)
    collect(out,dest,limit)
