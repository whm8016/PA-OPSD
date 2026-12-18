"""Verify unmodified rollouts, teacher and student positions and fixed route, CPU."""
import math
from tokenizers import Tokenizer
from . import ROOT,choices
from .support import validate,keyed
from .ship import pin
from ..math_state.panel import TOKENIZER,encode
from ...tutor_repair.task import read,write,digest,rows,add

def run(out,name):
    p,r,spec,cfg,done=validate(name)
    protocol=read(pin(name,"protocol.json"))
    assert all(v==spec[k] for k,v in protocol.items())
    assert done["steps"]==cfg["trainable"]==0 and not cfg["training"]
    assert spec["plan"]==digest(ROOT/"同前缀方案.md") and spec["locked"]==digest(ROOT/"执行锁定.md")
    assert spec["workers"]["choices.py"]==digest(out/"code"/"choices.py")
    assert cfg["gen"]["top_k"]==20 and 151645 in cfg["stops"]
    tok=Tokenizer.from_file(str(TOKENIZER))
    tasks=rows(p/"tasks.jsonl")
    full=rows(r/"raw.jsonl")
    local=keyed("quote_panel02")
    lookup={x["i"]:x for x in rows(pin("quote_panel02","rows.jsonl"))}
    assert done["n"]==len(full)==len(tasks)
    for row,job,i in zip(full,tasks,spec["ids"],strict=True):
        meta=lookup[i]
        assert row["i"]==job["i"]==i and meta["q"]==row["q"]==job["q"]
        assert row["prompts"].keys()==local[i].keys() and job["messages"]==local[i]
        for arm,x in local[i].items():
            assert row["prompts"][arm]==x["prompt"]==encode(tok,x["public"])
            assert x["prediction"]==meta["prediction"]
        assert (row["prompts"]["guided"]!=row["prompts"]["donor"])==meta["changed"]
        y=row["tokens"]
        assert tok.decode(y)==row["content"] and len(y)<=spec["cap"]
        assert row["ended"]==bool(y and y[-1] in cfg["stops"]) and set(y[:-1]).isdisjoint(cfg["stops"])
        assert len(row["trace"])==(6 if y else 0)
        for arm,x in row["trace"].items():
            assert all(len(v)==len(y) and all(map(math.isfinite,v)) for v in x.values() if type(v)==list)
            assert len(y)==x["n"] and min(x["kl"])>=-3e-6 and max(x["s_logp"]+x["t_logp"])<=1e-5
            assert min(x["grad"])>=0
            w=[3 if k<8 else 1 for k in range(len(y))]
            assert all(abs(u/sum(w)-v)<1e-6 for u,v in zip(w,x["weight"],strict=True))
            assert abs(sum(a*b for a,b in zip(w,x["kl"]))/sum(w)-x["loss"])<1e-5
            if arm in ("g_to_d","d_to_g") and not meta["changed"]:
                assert max(map(abs,x["kl"]))<1e-7 and max(x["grad"])<1e-7
            if arm in ("quote","guided","donor"):
                assert row["trace"]["focus"]["s_logp"]==x["s_logp"]
        for what,(head,a,b,tail) in choices.candidates(meta).items():
            c=row["check"][what]
            assert c["texts"]==[head+a+tail,head+b+tail]
            for key,s in zip(("right","wrong"),c["texts"]):
                assert tok.encode(s,add_special_tokens=False).ids[:c["position"]]==c["prefix"]+[c[key]]
            assert c["right"]!=c["wrong"] and c["logits"].keys()==local[i].keys()
            for key,v in c["logits"].items():
                assert v["diff"]==v["right"]-v["wrong"]
        add(out/"samples.jsonl",dict(i=i,q=row["q"],n=len(y),route=meta["prediction"],changed=meta["changed"],
                      tokens=y,ended=row["ended"],content=row["content"]))
    obj=dict(name=name,stage=spec["stage"],protocol=protocol,ids=spec["ids"],n=len(full),sha=digest(r/"raw.jsonl"),
        fixed=done["fixed"],steps=0,api=0,tokens=sum(len(x["tokens"]) for x in full),top_k=cfg["gen"]["top_k"],
        eos=sum(x["ended"] for x in full),peak=done["peak"],elapsed=done["elapsed"])
    write(out/"verified.json",obj)
    print({k:v for k,v in obj.items() if k not in ("protocol","ids")})
