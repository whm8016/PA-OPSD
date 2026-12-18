"""Where can conditional distillation change the draft? Per-position forward data only."""
from collections import Counter
import hashlib,re
import numpy as np
from tokenizers import Tokenizer
from . import BASE
from .common import checked,data,lines,dump
from .panel import TOKENIZER
from .gpu_check import validate

PAIRS={"math_raw":(1,0),"own_raw":(2,0),"swap_raw":(3,0),"own_math":(2,1),"own_swap":(2,3)}
def index_at(tok,ids,body,offset):
    # Never re-tokenize generated text. Prefixes can end inside a multi-byte character.
    for j in range(len(ids)):
        text=tok.decode(ids[:j+1]).rstrip("\ufffd")
        assert body.startswith(text)
        if len(text)>offset:return j
    raise ValueError("unmatched")

def spans(tok,x,text,q,visible):
    ids=x["tokens"]
    assert tok.decode(ids)==text
    ref=re.search(r"\[(\d+)\]你做([对错])了。",text)
    assert ref and ref[1] in visible
    first=index_at(tok,ids,text,ref.start(1))
    last=index_at(tok,ids,text,ref.end(1)-1)
    code=ref[1]
    # First digit which determines *which* displayed item was referenced.
    k=next(k for k in range(1,len(code)+1) if sum(t.startswith(code[:k]) for t in visible)==1)
    unique=index_at(tok,ids,text,ref.start(1)+k-1)
    right=index_at(tok,ids,text,ref.start(2))
    boundary=text.index("["+q+"]",ref.end())
    curr=index_at(tok,ids,text,boundary)
    role=re.compile("男生|女生|27|减数").search(text,boundary)
    assert role
    start=index_at(tok,ids,text,role.start())
    assert first<=unique<=last<right<curr<start<len(ids)
    assert ids[unique] in tok.encode(code,add_special_tokens=False).ids
    return dict(ref=code,first=first,last=last,unique=unique,correctness=right,boundary=curr,start=start,
                role=role[0],prefix8=tok.decode(ids[:8]),preview=tok.decode(ids[start:start+16]))

def run(out,archive,probe,panel,review):
    path=BASE/archive
    src=path/probe
    tok=Tokenizer.from_file(str(TOKENIZER))
    receipt=data.read_json(src/"done.json")
    cfg=data.read_json(src/"config.json")
    assert receipt["steps"]==receipt["api"]==0 and cfg["input"]==data.digest(path/"inputs.json")
    assert cfg["worker"]==data.digest(path/"probe.py") and cfg["worker"]==data.digest(out/"code"/"probe.py")
    assert receipt["sha"]==data.digest(src/"tokens.jsonl")
    shas={k:v for v,k in [line.split(maxsplit=1) for line in (path/"transfer.sha").read_text("utf8").splitlines()]}
    for name,digest in shas.items():
        f=(BASE.parent/"tutor_lineage_20261216_r1/weights01/live3" if name=="adapter_config.json" else path)/name
        assert data.digest(f)==digest
    for run in cfg["runs"]:
        proof=validate(path,run)[1]
        assert receipt["frozen"]==proof["frozen"]["sha"]
    raw=[r for r in data.read_jsonl(checked(review,"paired.jsonl")) if r["arm"]=="raw"]
    drafts=data.read_jsonl(src/"tokens.jsonl")
    assert len(raw)==len(drafts)==46 and receipt["tokens"]==sum(len(x["tokens"]) for x in drafts)
    paper={x["i"]:x for x in data.read_jsonl(checked(panel,"samples.jsonl"))}
    per=[]
    token_rows=[]
    for r,x in zip(raw,drafts,strict=True):
        assert x["i"]==r["i"] and x["order"]==r["order"] and x["logits_start"]==max(x["prompt_lengths"])-1
        v=np.array(x["values"])
        seq=x["tokens"]
        n=len(seq)
        assert v.shape==(n,len(cfg["columns"])) and np.all(np.isfinite(v))
        info=spans(tok,x,r["draft"],r["q"],paper[x["i"]]["results"])
        at=np.arange(n)
        indices={"early8":at<8,"distinguish":at==info["unique"],"reported_result":at==info["correctness"],
                 "history_explanation":(at>info["correctness"])&(at<info["boundary"]),
                 "first_role":at==info["start"],"role16":(at>=info["start"])&(at<info["start"]+16),
                 "current":(at>=info["start"])&(at<n-int(r["ended"])),"all":at>=0}
        effects={}
        weights=np.where(at<8,3.,1.)
        for pair,(a,b) in PAIRS.items():
            kl=v[:,cfg["columns"].index(pair+"_kl")]
            norm=v[:,cfg["columns"].index(pair+"_logit_distance")]
            change=v[:,a]!=v[:,b]
            assert min(kl)>-2e-5 and min(norm)>=0
            effects[pair]={}
            for name,mask in indices.items():
                assert mask.any()
                effects[pair][name]=dict(n=int(mask.sum()),kl_sum=float(kl[mask].sum()),distance_sum=float(norm[mask].sum()),
                    flip=int(change[mask].sum()),weighted=float((kl[mask]*weights[mask]).sum()/weights.sum()),
                    draft_logp_change=float((v[mask,a+4]-v[mask,b+4]).sum()))
        per.append(dict(i=r["i"],order=r["order"],q=r["q"],n=n,blind=r["num"],positions=info,results=effects,
                   hint_changed=r["changed"],shift=x["shift"]))
        for j,token in enumerate(seq):
            token_rows.append(dict(i=r["i"],order=r["order"],pos=j,piece=tok.decode([token],skip_special_tokens=False),
                token=token,tags=[name for name,mask in indices.items() if name!="all" and mask[j]],weight=int(weights[j]),
                **dict(zip(cfg["columns"],v[j].tolist(),strict=True))))
    lines(out/"samples.jsonl",per)
    lines(out/"tokens.jsonl",token_rows)
    def aggregate(group):
        report={}
        for k in PAIRS:
            report[k]={}
            for row in indices:
                l=[x["results"][k][row] for x in group]
                n=sum(z["n"] for z in l)
                report[k][row]=dict(n=n,avg_kl=sum(z["kl_sum"] for z in l)/n,
                    mean_distance=sum(z["distance_sum"] for z in l)/n,flips=sum(z["flip"] for z in l),
                    mean_weighted=sum(z["weighted"] for z in l)/len(l),mean_draft_logp=sum(z["draft_logp_change"] for z in l)/n)
        return dict(n=len(group),early_ref=sum(x["positions"]["unique"]<8 for x in group),
            early_fact=sum(x["positions"]["correctness"]<8 for x in group),early_role=sum(x["positions"]["start"]<8 for x in group),
            prefix=Counter(x["positions"]["prefix8"] for x in group),
            first_role_1based=np.percentile([x["positions"]["start"]+1 for x in group],[0,50,100]).tolist(),
            reference_1based=Counter(x["positions"]["unique"]+1 for x in group),
            fact_1based=Counter(x["positions"]["correctness"]+1 for x in group),effects=report)
    by={k:aggregate([x for x in per if fn(x)]) for k,fn in {
        "all":lambda x:True,"3261":lambda x:x["q"]=="3261","3817":lambda x:x["q"]=="3817",
        "changed":lambda x:x["hint_changed"],"unchanged":lambda x:not x["hint_changed"],
        "forward":lambda x:x["order"]=="forward","reverse":lambda x:x["order"]=="reverse"}.items()}
    dump(out/"results.json",by)
    dump(out/"receipt.json",dict(steps=0,api=0,source=receipt,transferred=len(shas),
         bridge=data.digest(out.parents[3]/"scripts/experiments/study_cards/bridge_opd.py"),
         shift=[s for x in per for s in x["shift"]]))
    for k,v in by.items():
        print(k,v["n"],v["early_ref"],v["first_role_1based"],v["prefix"])
    print(by["all"]["effects"]["own_raw"]["all"])
