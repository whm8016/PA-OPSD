"""Verify every generated token before attaching the fixed router/output diagnostic."""
from collections import Counter
from tokenizers import Tokenizer
from . import ROOT, PRIOR
from .ship import pin
from ...tutor_repair.task import read, rows, write, add, digest, split, facts
from ..math_state.panel import TOKENIZER, encode


def run(out, trial, panel):
    receipt=read(pin(trial,"returned.json"))
    folder=ROOT/trial
    p=folder/"payload"
    r=folder/"result"
    assert receipt["exit"]==0 and receipt["archive"]==digest(folder/"return.tar")
    assert all(digest(folder/k)==d for k,d in receipt["files"].items())
    spec=read(p/"bind.json")
    assert all(digest(p/k)==v for k,v in spec["files"].items())
    assert digest(p/"tasks.jsonl")==digest(pin(panel,spec["mode"]+".jsonl"))
    assert digest(pin(panel,"manifest.json"))==spec["panel"]
    assert spec["plan"]==digest(ROOT/"预案.md")
    if spec.get("quote"):
        assert spec["quote"]==digest(ROOT/"旧题摘录预案.md")
        assert spec["arms"]==read(ROOT/panel/"manifest.json")["arms"]
    if spec.get("feedback"):
        assert spec["feedback"]==digest(ROOT/"第一轮后经验方案.md")
        assert spec["arms"]==read(ROOT/panel/"manifest.json")["arms"]
    cfg,freeze,done=(read(r/name) for name in ("config.json","freeze.json","done.json"))
    assert read(r/"status.json")["status"]=="done" and cfg["sha"]==digest(p/"bind.json")
    assert cfg["api"]==done["api"]==cfg["steps"]==done["steps"]==done["gradients"]==freeze["trainable"]==0
    assert done["before"]==done["after"]==freeze["sha"]==spec["tensor_sha"] and done["unchanged"]
    assert cfg["parent"]==spec["teacher"] and cfg["bf16"] and not cfg["do_sample"] and cfg["seed"]==1218
    assert freeze["tensors"]==392 and freeze["modules"]==196
    assert done["responses"]==digest(r/"responses.jsonl")
    tasks=rows(p/"tasks.jsonl")
    drafts=rows(r/"responses.jsonl")
    assert cfg["n"]==done["n"]==len(tasks)==len(drafts)
    tok=Tokenizer.from_file(str(TOKENIZER))
    original={(x["i"],x["order"]):x["draft"] for x in rows(PRIOR/"reading01/paired.jsonl") if x["arm"]=="raw"}
    cases={x["i"]:x for x in rows(PRIOR/"panel02/samples.jsonl")}
    lookup={x["i"]:x for x in rows(pin(panel,"rows.jsonl"))}
    if spec.get("quote"):
        cases=lookup
    raw_equal=raw_compare=0
    got={}
    for t,d in zip(tasks,drafts,strict=True):
        assert all(t[k]==d[k] for k in ("i","order","arm","prediction","prompt"))
        item=cases[t["i"]]
        assert t["prediction"]==item["prediction"] and encode(tok,t["public"])==d["prompt"]
        assert split(t)[0]==item["source"]
        current,yes,no=facts(t)
        assert current==item["q"] and dict.fromkeys(yes,1)|dict.fromkeys(no,0)==item["results"]
        assert len(d["tokens"])<=192 and tok.decode(d["tokens"])==d["content"]
        assert d["ended"]==bool(d["tokens"] and d["tokens"][-1] in freeze["stop"])
        if t["arm"]=="raw" and (t["i"],t["order"]) in original:
            raw_equal+=int(d["content"]==original[t["i"],t["order"]])
            raw_compare+=1
        if t["arm"] in ("raw","repeat"):
            got[t["i"]]=d["prediction"]
        add(out/"paired.jsonl",dict(i=d["i"],order=d["order"],arm=d["arm"],q=current,
            prediction=d["prediction"],content=d["content"],ended=d["ended"],results=item["results"],
            n=len(d["tokens"]),changed=lookup[d["i"]]["changed"]))
    reference={v["id"]:v for v in rows(PRIOR/"endpoint_score01/paired.jsonl")[:420]}
    matrix=Counter()
    for i,pred in got.items():
        ref=reference[cases[i]["id"]]
        assert ref["q"]==cases[i]["q"] and ref["index"]+1==i
        matrix[ref["gold"],pred]+=1
        add(out/"router.jsonl",dict(i=i,q=ref["q"],gold=ref["gold"],prediction=pred))
    receipt=dict(n=len(drafts),mode=spec["mode"],worker=digest(p/"forward.py"),teacher=spec["teacher"],panel=spec["panel"],
                 base=cfg["base"]["verified"],api=0,steps=0,archive=digest(folder/"return.tar"),seed=cfg["seed"],
                 tokens=sum(len(t["tokens"]) for t in drafts),eos=sum(t["ended"] for t in drafts),
                 empty=sum(not t["content"].strip() for t in drafts),peak=done["peak"],same_raw=raw_equal,
                 raw_count=sum(d["arm"]=="raw" for d in drafts),raw_with_prior=raw_compare,router_n=len(got),router_correct=sum(n for (a,b),n in matrix.items() if a==b),
                 router="fixed previous out-of-fold prediction; not generated in this run",input_tokens=[min(cfg["prompt_lengths"]),max(cfg["prompt_lengths"])])
    write(out/"verified.json",receipt)
    print({k:v for k,v in receipt.items() if k not in ("teacher","base","archive","worker")})
