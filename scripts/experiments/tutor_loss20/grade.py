"""Pinned LongTutor Content subtask. Replay original parsing locally before any reuse."""
import random,sys,math
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
from . import R,DK,NEXT,sha,rows,read,dump,lines,hidden,SRC,DEV
from ..dk_teacher128 import grade as engine
from ..opd_evolution_research import content_deck as deck
from ..opd_evolution_research.adaptive.policy import KEYS

ROOT=R/"content"
C=ROOT/"calls"
OLD=DK/"content"
CAP=700
RETRIES=18
CFG=dict(commit=deck.UPSTREAM,sha=deck.GRADER,helper=deck.HELPER,gold=deck.REFERENCE,
         model=deck.MODEL,url=deck.GATEWAY,temperature=0,max_tokens=2500)
OLD_CFG=dict(**CFG,authorized=600,extra_cap=40)
ARMS=("b0","b1","b2","b3","b5")
def write_once(path,obj):
    if not path.exists():dump(path,obj)
    assert read(path)==obj

def rules():
    # Same user task and shared cap across both controllers, including retries.
    cfg=read(NEXT/"plan.json")
    assert cfg["content_max"]==300 and CAP+cfg["content_max"]==1000
    assert len(list((NEXT/"content/calls").glob("*.claim")))<=300
    assert "1,000" in Path("AGENTS.md").read_text("utf-8-sig")
    assert read(OLD/"config.json")==OLD_CFG
    assert engine.budget(C)[0]<=CAP
    assert deck.UPSTREAM=="ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    assert deck.MODEL=="deepseek-v4-flash" and deck.GATEWAY.rstrip("/")=="https://myai.bupt.edu.cn/llm-gw/v1"

def replay(sc,j,folder):
    # The official entry parses every response, including old ones. No SDK client here.
    out=sorted(folder.glob(j["slot"]+".*.score"))
    if not out:return None
    f=out[-1];m=read(f)
    assert m["key"]==j["key"] and m["slot"]==j["slot"]
    if m["scores"] is None:return None
    calls=[]
    def create(**kw):
        assert deck.digest(kw["messages"])==j["key"] and kw["model"]==deck.MODEL
        assert kw["temperature"]==0 and kw["max_completion_tokens"]==2500
        claim=read(f.with_suffix(".claim"))
        raw=read(f.with_suffix(".json"))
        assert raw["model"]==claim["model"]==deck.MODEL and claim["slot"]==j["slot"]
        assert claim["key"]==j["key"] and len(raw["choices"])==1
        calls.append(1)
        return NS(choices=[NS(message=NS(content=raw["choices"][0]["message"]["content"]))])
    shim=NS(chat=NS(completions=NS(create=create)))
    with patch.object(sys.modules["openai_helper"],"_get_openai_client",lambda *a,**kw:shim):
        s,reason,error=sc._grade_content_with_gpt(sc.GradeConfig(deck.MODEL,0,2500,1,False),j["pred"],j["gold"])
    assert len(calls)==int(bool(j["key"])) and set(s)==set(KEYS)
    assert s==m["scores"] and reason==m["reason"] and error==m["error"]
    return dict(source=f.as_posix(),sha=sha(f),scores=s)

def cache(sc,refs):
    archive={}
    # Use exact same 140 inputs, IDs, official messages, judge and parsing only.
    for a in ("joint","feedback","continue","demo"):
        f=DK/(a+"01")
        assert sha(f/"payload/dev.jsonl")==sha(DEV) and read(f/"verified.json")["n"]==140
        tasks=engine.bind(a,sc,refs,job=f,directory=OLD)
        for j in tasks:
            result=replay(sc,j,OLD/"calls")
            assert result is not None
            archive.setdefault((j["id"],j["key"]),result)
    return archive

def arrange(by,prior):
    assert by and all(len(v)==140 for v in by.values())
    chosen=[];dup={};rng=random.Random(42)
    seen=dict(prior)
    order=list(range(140));rng.shuffle(order)
    for i in order:
        batch=[v[i] for v in by.values()]
        assert len({v["id"] for v in batch})==len({v["gold"] for v in batch})==1
        rng.shuffle(batch)
        for j in batch:
            k=(j["id"],j["key"])
            if k in seen:
                dup[j["slot"]]=seen[k]
            else:
                chosen.append(j)
                seen[k]=dict(repeat=j["slot"])
    return chosen,dup

def prepare(sc,refs,arms,directory):
    rules()
    assert len(arms)==len(set(arms)) and set(arms)<=set(ARMS)
    by={}
    base=rows(DK/"joint01/result/responses.jsonl")
    for arm in arms:
        job=R/(arm+"_fit01")
        ck=read(job/"verified.json")
        assert ck["key"]==arm and ck["n"]==140 and ck["steps"]==32 and ck["deterministic"]
        assert ck["sha"]==sha(job/"result/responses.jsonl")
        assert sha(job/"payload/dev.jsonl")==sha(DEV)
        pred=rows(job/"result/responses.jsonl")
        assert all((x["prompt"],x["id"],x["prediction"])==(y["prompt"],y["id"],y["prediction"]) for x,y in zip(base,pred,strict=True))
        by[arm]=engine.bind(arm,sc,refs,job=job,directory=directory)
    jobs,duplicates=arrange(by,cache(sc,refs))
    sched=dict(arms=list(arms),ordered=[j["slot"] for j in jobs],duplicates=duplicates,seed=42,cap=CAP,retries=RETRIES,
               reserved_for_other_arm=300,upstream=CFG,files={a:sha(directory/(a+".jsonl")) for a in arms})
    write_once(directory/"schedule.json",sched)
    return by,jobs,duplicates

def batches(sc,refs):
    arms=read(ROOT/"active.json")["arms"]
    by,js,_=prepare(sc,refs,arms,ROOT)
    assert sum(bool(j["key"]) for j in js)<=CAP
    yield "paired",js

def post(folder):
    sc,refs=deck.source()
    arms=read(ROOT/"active.json")["arms"]
    by,js,aliases=prepare(sc,refs,arms,ROOT)
    assert read(ROOT/"config.json")==dict(**CFG,authorized=CAP,extra_cap=RETRIES)
    alljobs={j["slot"]:j for ls in by.values() for j in ls}
    result={}
    for arm,ls in by.items():
        rec=[]
        for j in ls:
            match=aliases.get(j["slot"])
            if match and "source" in match:
                assert sha(Path(match["source"]))==match["sha"]
                source=match
            else:
                r=alljobs[match["repeat"]] if match else j
                assert (r["id"],r["key"])==(j["id"],j["key"])
                source=replay(sc,r,C)
            rec.append(dict(id=j["id"],index=len(rec),key=j["key"],slot=j["slot"],record=source,
                            reused=bool(match),scores=source["scores"] if source else None))
        lines(folder/(arm+".jsonl"),rec)
        result[arm]=dict(n=len(rec),valid=sum(x["scores"] is not None for x in rec),
                         reused=sum(x["reused"] for x in rec),sha=sha(folder/(arm+".jsonl")))
    budget,extra=engine.budget(C)
    assert budget<=CAP and extra<=RETRIES
    claims=[read(f) for f in C.glob("*.claim")]
    assert sorted(j["seq"] for j in claims)==list(range(1,budget+1))
    usage=[read(f)["usage"] for f in C.glob("*.json")]
    meta=dict(config=CFG,calls=budget,retries=extra,raw=len(usage),errors=len(list(C.glob("*.error"))),
              unknown=budget-len(usage)-len(list(C.glob("*.error"))),
              usage={k:sum(u[k] for u in usage) for k in ("prompt_tokens","completion_tokens","total_tokens")},results=result)
    dump(folder/"verified.json",meta)
    print(meta)

def main():
    hidden();rules()
    mode,tag,*arms=sys.argv[1:]
    assert tag.isalnum()
    if mode=="score":
        assert tuple(arms) in (ARMS,ARMS[:4])
        ROOT.mkdir(exist_ok=True)
        write_once(ROOT/"active.json",dict(arms=arms,config=CFG,cap=CAP,total=1000,other_cap=300))
        by,js,dups=prepare(*deck.source(),arms,ROOT)
        assert len(js)<=CAP
        print("jobs",len(js),"cached",len(dups),flush=True)
        engine.execute(ROOT,CAP,RETRIES,batches)
        folder=R/tag;folder.mkdir()
        post(folder)
    elif mode=="validate":
        folder=R/tag;folder.mkdir()
        sc,refs=deck.source()
        old=cache(sc,refs)
        report=dict(api=0,archived=560,distinct=len(old),config=CFG,
                    replayed_by_sha=sha(Path(engine.__file__)),rules=sha(Path("AGENTS.md")))
        dump(folder/"verified.json",report)
        print(report)
    elif mode=="offline":
        folder=R/tag;folder.mkdir()
        _,js,aliases=prepare(*deck.source(),arms,folder)
        print("offline",len(js),len(aliases))
    elif mode=="post":
        folder=R/tag;folder.mkdir()
        post(folder)
    else:raise ValueError(mode)
if __name__=="__main__":main()
