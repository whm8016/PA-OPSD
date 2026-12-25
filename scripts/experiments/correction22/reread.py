"""A post hoc, counterbalanced re-read of the existing 2x2. Does not write to prior runs."""
import sys
from pathlib import Path
from . import R,P,PREV,dump,read,rows,sha,lines,hidden
from .four import align_sources,SIGN,SIDE
from .compare import metrics
from .readback import RUBRIC,records,recover
from ..dk_teacher128.compare import bootstrap

PRE=R/"pairedold01"
RULE=R/"两轮原文约定.md"
LABELS=("error","progress","direct","uncertain","unsupported","flip","process","elsewhere","transfer")
SEED=122021
def load():
    s=read(PRE/"verified.json")
    assert sha(PRE/"paired.jsonl")==s["data"]
    paths={k:Path(v["path"]) for k,v in s["groups"].items()}
    assert paths==dict(demo=PREV/"demo_fit01",jointdk=PREV/"jointdk_fit01",ce=R/"ce_fit02",mix=R/"mix_fit02")
    assert all(all(s["groups"][k][t]==h for t,h in v.items()) for k,v in align_sources(paths).items())
    data={}
    for k,d in paths.items():
        assert sha(d/"result/responses.jsonl")==s["groups"][k]["answers"]
        data[k]=[dict(id=x["id"],text=x["content"],ntokens=len(x["tokens"])) for x in rows(d/"result/responses.jsonl")]
    return data

def package(dest):
    raw=load()
    deck,key=records(rows(P/"dev.jsonl"),raw,SEED)
    assert all(len(v)==140 for v in raw.values()) and len(deck)==140
    assert sum(x["image"] for x in deck)==54
    (dest/"batches").mkdir()
    for a,ls in raw.items():lines(dest/(a+".jsonl"),ls)
    lines(dest/"blind.jsonl",deck);lines(dest/"key.jsonl",key)
    v=dict(mode="dev",n=len(deck),distinct=sum(len(x["answers"]) for x in deck),seed=SEED,arms=list(raw),
           rubric=sha(RUBRIC),rules=sha(RULE),inputs=sha(PRE/"verified.json"),code=sha(Path(__file__)),
           files={f.name:sha(f) for f in dest.glob("*.jsonl")},api=0,steps=0)
    dump(dest/"verified.json",v)
    print("blind",v["n"],v["distinct"])

def agreement(a,b):
    assert len(a)==len(b) and all(x["id"]==y["id"] and x["reply"]==y["reply"] and
        x["qid"]==y["qid"] and x["i"]==y["i"] for x,y in zip(a,b,strict=True))
    nums={}
    for f in LABELS:
        both=sum(x[f] and y[f] for x,y in zip(a,b,strict=True))
        left=sum(x[f] for x in a)
        right=sum(y[f] for y in b)
        changed=[x["i"]+1 for x,y in zip(a,b,strict=True) if x[f]!=y[f]]
        assert len(changed)==left+right-2*both
        nums[f]=dict(earlier=left,new=right,both=both,n=len(a),same=len(a)-len(changed),changed=changed)
    return nums

def interaction(sub,k):
    ids=[x["qid"] for x in sub["ce"]]
    dif=[sum(s*int(sub[a][i][k]) for a,s in SIGN.items()) for i in range(len(ids))]
    return dict(n=len(ids),value=sum(dif)/len(dif),ci=bootstrap(dif,ids))

def summarize(dest,tag):
    d=R/tag;v=read(d/"verified.json")
    assert v["rules"]==sha(RULE) and v["inputs"]==sha(PRE/"verified.json")
    assert v["code"]==sha(Path(__file__))
    for k,ls in load().items():assert rows(d/(k+".jsonl"))==ls
    by=recover(d)
    old=R/"localdev01";o=read(old/"verified.json")
    prev={}
    for k in ("ce","mix"):
        f=old/(k+".jsonl")
        assert o["records"][k]==sha(f)
        prev[k]=rows(f)
    agg={}
    for title,idset in [("all",range(140)),("text",[x["i"] for x in by["ce"] if not x["image"]]),
                       ("image",[x["i"] for x in by["ce"] if x["image"]])]:
        sub={a:[ls[i] for i in idset] for a,ls in by.items()}
        m=metrics(sub,LABELS,SIDE)
        m["agreement"]={k:agreement([prev[k][i] for i in idset],sub[k]) for k in prev}
        m["interaction"]={k:interaction(sub,k) for k in LABELS}
        agg[title]=m
    assert [agg[k]["n"] for k in ("all","text","image")]==[140,86,54]
    for k,ls in by.items():lines(dest/(k+".jsonl"),ls)
    dump(dest/"verified.json",dict(pairs=agg,origin=v["inputs"],review=sha(d/"lock.json"),
          first=sha(old/"verified.json"),source=tag,records={k:sha(dest/(k+".jsonl")) for k in by},api=0,steps=0))
    print(agg["text"]["arms"])
if __name__=="__main__":
    hidden()
    mode,tag,*args=sys.argv[1:]
    assert tag.isalnum()
    dest=R/tag
    dest.mkdir()
    if mode=="prepare":package(dest)
    elif mode=="summary":summarize(dest,*args)
    else:raise ValueError(mode)
