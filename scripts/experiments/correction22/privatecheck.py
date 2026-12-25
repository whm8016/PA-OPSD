"""Compare the fixed privileged excerpt with the fallback target before looking at deployed scores."""
import sys,re
from collections import Counter
from . import R,P,rows,read,lines,sha,dump,hidden,card,qid
from .panel import get_plan
from .readback import RUBRIC,records,recover
from ..expert21 import encode

def source(x):
    assert x["teacher"][:-1]==x["public"][:-1]
    s=x["teacher"][-1]["content"];base=x["public"][-1]["content"]
    assert s.startswith(base)
    prefix,e=s[len(base):].split("教学示范中可参考的片段（仅供备课）\n")
    raw,instruction=e.strip().rsplit("\n请按给定学情",1)
    raw=raw.strip()
    assert prefix.strip().startswith("教师备课") and raw and "历史事实只以学情记录为准" in instruction
    ids=lambda s:re.findall(r"\[(\d+)\]",s)
    good={h.splitlines()[0][1:-1] for h in card(x)["可引用历史"] if h.endswith("正确")}
    bad={h.splitlines()[0][1:-1] for h in card(x)["可引用历史"] if h.endswith("错误")}
    assert set(ids(instruction))==good
    refs=set(ids(raw))
    return dict(id=x["id"],text=raw,ntokens=len(encode(raw)),flags=dict(
        seen=int(bool(refs)),outside=int(bool(refs-good-bad-{qid(x)})),current=int(qid(x) in refs),
        cited_right=int(bool(refs&good)),cited_wrong=int(bool(refs&bad)),directive=int(bool(good)),
        mentions=sorted(refs),math=prefix.strip(),instruction="请按给定学情"+instruction))

def pack(tag):
    dest=R/tag
    dest.mkdir()
    (dest/"batches").mkdir()
    fit=rows(P/"fit.jsonl")
    assert [x["id"] for x in fit]==get_plan()["fit"]
    clips=[source(x) for x in fit]
    deck,key=records(fit,dict(excerpt=clips),seed=42023)
    assert len(deck)==128 and sum(u["image"] for u in deck)==46
    for k,ls in [("excerpt",clips),("blind",deck),("key",key)]:lines(dest/(k+".jsonl"),ls)
    dump(dest/"verified.json",dict(mode="excerpt",n=128,distinct=128,arms=["excerpt"],seed=42023,api=0,
        files={f.name:sha(f) for f in dest.glob("*.jsonl")},answers=sha(P/"fit.jsonl"),rubric=sha(RUBRIC)))
    print("excerpts",len(clips),sum(x["flags"]["outside"] for x in clips),sum(x["flags"]["current"] for x in clips))

def summary(dest,tag,demos):
    dest.mkdir()
    d=R/tag
    examples=rows(P/"fit.jsonl")
    assert rows(d/"excerpt.jsonl")==[source(x) for x in examples] and read(d/"verified.json")["answers"]==sha(P/"fit.jsonl")
    private=recover(d)["excerpt"]
    demo=R/demos
    assert read(demo/"verified.json")["raw"]==sha(demo/"targets.jsonl")
    goals=rows(demo/"targets.jsonl")
    assert [z["id"] for z in private]==[z["id"] for z in goals]==get_plan()["fit"]
    pairs={}
    for k in ["error","progress","direct","uncertain","flip","process","elsewhere","unsupported","transfer"]:
        def idx(a,b):
            return [u["i"] for u,v in zip(private,goals,strict=True) if u[k]==a and v[k]==b]
        pairs[k]=dict(excerpt_only=idx(1,0),ce_only=idx(0,1),both=idx(1,1),neither=idx(0,0))
    def stats(m):
        return dict(n=len(m),**{k:sum(x[k] for x in m) for k in pairs})
    cards={k:sum(x["flags"][k] for x in private) for k in ["seen","outside","current","cited_right","cited_wrong","directive"]}
    totals={k:dict(plain=stats([x for x in m if not x["image"]]),all=stats(m)) for k,m in (("excerpt",private),("ce",goals))}
    lines(dest/"excerpt.jsonl",private)
    dump(dest/"verified.json",dict(source=tag,control=demos,n=128,totals=totals,card=cards,paired=pairs,
        source_sha=sha(d/"lock.json"),control_sha=sha(demo/"verified.json"),raw=sha(dest/"excerpt.jsonl"),api=0))
    print(cards,totals)
if __name__=="__main__":
    hidden()
    mode,tag,*args=sys.argv[1:]
    if mode=="pack":pack(tag)
    elif mode=="summary":summary(R/tag,*args)
    else:raise ValueError(mode)
