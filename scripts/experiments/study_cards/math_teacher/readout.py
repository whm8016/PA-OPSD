"""Evaluate one or two verified generations with identical prompt order. GPU sees no notes or labels."""
from tokenizers import Tokenizer
from .ship import pin,launch,collect,PY,MODEL,ADAPTER
from .support import start,bind,keyed
from .mechanism import public,TRAIN
from . import ROOT
from ..math_state.panel import TOKENIZER
from ...tutor_repair.task import read,write,digest,rows,add

def selected(proof,expected):
    rec=read(pin(proof,"verified.json"))
    assert rec["stage"]==expected and rec["strict_determinism"]
    assert rec["protocol"]["plan"]==digest(ROOT/"小样本机制验证.md")
    return rec

def run(out,stage,first,*prereqs):
    assert stage in ("test","first","second")
    assert len(prereqs)=={"test":0,"first":1,"second":2}[stage]
    proof=prereqs[-1] if prereqs else None
    second=prereqs[0] if stage=="second" else None
    g1=selected(first,"g1")
    roster={r["i"]:r for r in rows(pin("quote_panel02","rows.jsonl"))}
    tasks=keyed("quote_panel02")
    forms=["gpu_shared.py","deploy.py","deployment_worker.py"]
    p,meta=start(out,"quote_panel02","access01",forms)
    assert g1["fixed"]==meta["snapshot"] and digest(p/"deploy.py")==g1["protocol"]["workers"]["deploy.py"]
    # Inference contains only raw. All rows are preserved, no padding shared with privileged arms.
    tok=Tokenizer.from_file(str(TOKENIZER))
    held=[i for i in sorted(roster) if i not in TRAIN]
    assert len(held)==52 and sum(roster[i]["q"] not in ("2291","1101") for i in held)==46
    subset=held[:4] if stage=="test" else held
    # Within a run the batch layout is identical for all models. The 4-row
    # initial check has a different layout from the scored runs and is excluded.
    for i in subset:
        r=roster[i]
        add(p/"public.jsonl",public(tasks[i]["raw"],r,tok))
        add(out/"samples.jsonl",{k:r[k] for k in ("i","q","anchor","group","live3","reversible")})
    spec=dict(meta,plan=g1["protocol"]["plan"],sample_sha=digest(p/"public.jsonl"),stage=stage,batch=4 if stage=="test" else 8,
              worker=digest(p/"deployment_worker.py"),deploy=digest(p/"deploy.py"),limit=192,repetition_penalty=1.05,ids=subset,
              do_sample=False,train=False)
    models={}
    if stage=="test":
        models["base"]=None
        models["g1_live_42"]=g1["checkpoints"]["live_42"]
    if stage!="test":
        checked=read(pin(proof,"verified.json"))
        assert checked["stage"]=="test" and checked["worker"]==spec["worker"] and checked["deploy"]==spec["deploy"]
        if stage=="first":models["base"]=None
        ref=g1 if stage=="first" else selected(second,"g2")
        assert ref["protocol"]==g1["protocol"]
        for name,x in ref["checkpoints"].items():
            prefix=ref["stage"]
            if stage=="second":
                src=name if not name.startswith(("sham_","updated_")) else "live_"+name.split("_")[-1]
                assert x["parent"]==g1["checkpoints"][src]["weights"]
            models[prefix+"_"+name]=x
    spec.update(models=models)
    write(out/"inputs.json",spec)
    bind(out,spec)
    limit=1500 if stage=="test" else 10800
    dest=launch(out,p,f"{PY} -u deployment_worker.py {MODEL} {ADAPTER}",limit)
    collect(out,dest,limit)
