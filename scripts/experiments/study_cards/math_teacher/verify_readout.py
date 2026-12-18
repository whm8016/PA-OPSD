"""Verify matched unassisted generation; never filter empty replies or operational failures."""
from tokenizers import Tokenizer
from .ship import pin
from .support import keyed,validate
from .routes import verify_fixed
from .mechanism import public,TRAIN
from . import ROOT
from ..math_state.panel import TOKENIZER
from ...tutor_repair.task import read,write,digest,rows,add
from .verify_mechanism import audit_text

def run(out,name,first=None):
    p,r,spec,cfg,done=validate(name)
    assert not cfg["training"] and not cfg["trainable"] and not done["steps"]
    assert spec["worker"]==digest(p/"deployment_worker.py") and spec["deploy"]==digest(p/"deploy.py")
    assert spec["sample_sha"]==digest(p/"public.jsonl")
    assert all(spec[k]==v for k,v in read(pin(name,"inputs.json")).items())
    assert digest(ROOT/"小样本机制验证.md")==spec["plan"] and spec["plan"]==read(pin(name,"inputs.json"))["plan"]
    tok=Tokenizer.from_file(str(TOKENIZER))
    prompts=rows(p/"public.jsonl")
    tasks=keyed("quote_panel02")
    roster={r["i"]:r for r in rows(pin("quote_panel02","rows.jsonl"))}
    ids=[i for i in sorted(tasks) if i not in TRAIN]
    if spec["stage"]=="test":ids=ids[:4]
    assert ids==spec["ids"]==[x["i"] for x in prompts]
    assert [public(tasks[i]["raw"],roster[i],tok) for i in ids]==prompts
    if spec["stage"]=="second":
        previous=read(pin(first,"verified.json"))
        assert previous["stage"]=="first"
        for f in ("batch","sample_sha","worker","deploy","revision","base","snapshot"):
            if f in spec:assert previous[f]==spec[f]
        assert previous["raw"]==digest(pin(first,"samples.jsonl"))
        reference={x["i"]:x for x in rows(pin(first,"samples.jsonl")) if x["label"]=="base"}
    replies=rows(r/"replies.jsonl")
    assert len(replies)==done["n"]==len(ids)*len(spec["models"])
    by_label={}
    seen=set()
    for k,proof in spec["models"].items():
        expected=proof["weights"] if proof else spec["snapshot"]
        assert done["models"][k]==expected
        block=[x for x in replies if x["label"]==k]
        for j,(x,prompt) in enumerate(zip(block,prompts,strict=True)):
            assert (k,x["i"]) not in seen
            seen.add((k,x["i"]))
            assert all(x[z]==prompt[z] for z in ("i","q","prompt","prediction"))
            audit_text(tok,x,cfg,prompt)
            b=spec["batch"]
            offset=j//b*b
            assert x["batch"]==j//b and x["pad"]+len(x["prompt"])==max(len(t["prompt"]) for t in prompts[offset:offset+b])
            if spec["stage"]=="second":
                assert all(x[t]==reference[x["i"]][t] for t in ("pad","batch","prompt","q","prediction"))
            u=roster[x["i"]]
            y={f:x[f] for f in x if f!="prompt"}
            add(out/"samples.jsonl",dict(**y,results=u["results"],anchor=u["anchor"],live3=u["live3"],
               group=u["group"],other_question=x["q"] not in ("2291","1101"),excerpt=u["excerpt"],
               n=len(x["tokens"]),prompt=x["prompt"]))
        by_label[k]=dict(n=len(block),blank=sum(not x["content"].strip() for x in block),eos=sum(x["ended"] for x in block),
           tokens=sum(len(x["tokens"]) for x in block),weights=expected,nonempty_count=sum(bool(x["content"].strip()) for x in block))
    route=verify_fixed(out,replies)
    obj=dict(**{k:spec[k] for k in ("stage","sample_sha","batch","worker","deploy","base","snapshot","plan")},
             name=name,raw=digest(out/"samples.jsonl"),api=0,steps=0,archive=digest(ROOT/name/"return.tar"),
             readouts=by_label,diagnosis=route,n=done["n"],peak=done["peak"],elapsed=done["elapsed"])
    write(out/"verified.json",obj)
    print(done["n"],route["correct"],route["n"],"held",done["elapsed"],{k:t["eos"] for k,t in by_label.items()})
