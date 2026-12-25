"""Replay exact Content requests and delegate all parsing, grading and failures to the pinned grader."""
import sys, time, re
from pathlib import Path
from . import R, PREV, DK, P, BASE, ARMS, JUDGE_CAP, REVIEW_CAP, read, rows, sha, dump, lines, hidden
from .broker import safe
from .panel import get_plan
from ..opd_evolution_research import content_deck as deck
from ..dk_teacher128 import grade as engine
from ..tutor_loss20.grade import replay, arrange, CFG, write_once
from ..paper21 import score as prior

ROOT=R/"content"
C=ROOT/"calls"
EXTRA=60

def check():
    cfg=get_plan()
    assert cfg["official"]==CFG and cfg["judge_cap"]==JUDGE_CAP and cfg["judge_retries"]==EXTRA
    assert JUDGE_CAP==480 and REVIEW_CAP+JUDGE_CAP==916 and not cfg["sealed"]
    assert deck.UPSTREAM=="ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    assert deck.MODEL=="deepseek-v4-flash" and deck.GATEWAY.rstrip("/")=="https://myai.bupt.edu.cn/llm-gw/v1"
    assert read(prior.old.OLD/"config.json")==prior.old.OLD_CFG
    for folder in (prior.old.ROOT, prior.ROOT):
        assert all(read(folder/"config.json")[k]==v for k,v in CFG.items())
    if (ROOT/"config.json").exists():
        assert read(ROOT/"config.json")==dict(**CFG,authorized=JUDGE_CAP,extra_cap=EXTRA)
    return safe()

def fit_jobs(labels):
    result={}
    for label in labels:
        key=re.fullmatch(r"(ce|kl|mix)_fit[0-9]+",label)
        assert key and key[1] not in result
        arm=key[1]; job=R/label
        ck=read(job/"verified.json")
        assert ck["key"]==arm and ck["n"]==140 and ck["fit"]==128 and ck["steps"]==32 and ck["deterministic"]
        assert ck["sha"]==sha(job/"result/responses.jsonl") and ck["unmodified_teacher"]==BASE and ck["reloaded"]
        assert sha(job/"payload/dev.jsonl")==sha(P/"dev.jsonl")
        assert sha(job/"payload/bind.json")==ck["bind"]
        pred=rows(job/"result/responses.jsonl")
        base=rows(DK/"demo01/result/responses.jsonl")
        assert all((x["prompt"],x["prediction"],x["id"])==(y["prompt"],y["prediction"],y["id"])
                   for x,y in zip(pred,base,strict=True))
        result[arm]=job
    assert set(result)==set(ARMS)
    return {k:result[k] for k in ("mix","ce","kl")}

def archive(sc,refs):
    cache=prior.cache(sc,refs)
    for arm in ("demo","jointdk","oec","first","full"):
        assert (prior.ROOT/(arm+".jsonl")).is_file()
        for j in prior.tasks(arm,sc,refs):
            key=(j["id"],j["key"])
            if key in cache: continue
            v=replay(sc,j,prior.C)
            if v: cache[key]=v
    return cache

def audit(dest,sc,by,dups,prior_count):
    alljobs={j["slot"]:j for ls in by.values() for j in ls}
    result={}
    for arm,ls in by.items():
        rec=[]
        for j in ls:
            alias=dups.get(j["slot"])
            if alias and "source" in alias:
                assert sha(Path(alias["source"]))==alias["sha"]
                source=alias
            else:
                r=alljobs[alias["repeat"]] if alias else j
                assert (r["id"],r["key"])==(j["id"],j["key"])
                source=replay(sc,r,C)
            rec.append(dict(id=j["id"],index=len(rec),key=j["key"],slot=j["slot"],record=source,
                        reused=bool(alias),scores=source["scores"] if source else None))
        lines(dest/(arm+".jsonl"),rec)
        result[arm]=dict(n=len(rec),valid=sum(x["scores"] is not None for x in rec),
                         reused=sum(x["reused"] for x in rec),sha=sha(dest/(arm+".jsonl")))
    budget,extra=engine.budget(C)
    assert budget<=JUDGE_CAP and extra<=EXTRA
    assert sorted(read(p)["seq"] for p in C.glob("*.claim"))==list(range(1,budget+1))
    assert check()["calls_content"]==budget
    usage=[read(f)["usage"] for f in C.glob("*.json")]
    errors=len(list(C.glob("*.error")))
    meta=dict(config=CFG,calls=budget,new=budget-prior_count,retries=extra,raw=len(usage),errors=errors,
              unanswered=budget-len(usage)-errors,
              usage={k:sum(u[k] for u in usage) for k in ("prompt_tokens","completion_tokens","total_tokens")},results=result)
    dump(dest/"verified.json",meta)
    print(meta,flush=True)

def run(mode,tag,labels):
    hidden()
    before=check()
    assert tag.isalnum() and mode in ("validate","dry","score","post")
    dest=R/tag
    dest.mkdir()
    sc,refs=deck.source()
    cache=archive(sc,refs)
    if mode=="validate":
        assert not labels
        dump(dest/"verified.json",dict(previous=len(cache),official=CFG,api=0))
        print("verified",len(cache))
        return
    ROOT.mkdir(exist_ok=True)
    fits=fit_jobs(labels)
    def collect(sc,refs):
        return {a:engine.bind(a,sc,refs,job=j,directory=ROOT) for a,j in fits.items()}
    by=collect(sc,refs)
    jobs,dups=arrange(by,cache)
    sched=dict(labels=[p.name for p in fits.values()],ordered=[j["slot"] for j in jobs],
               cached=dups,seed=42,upstream=CFG,cap=JUDGE_CAP,retries=EXTRA,
               answers={a:sha(j/"result/responses.jsonl") for a,j in fits.items()})
    assert len(jobs)+len(dups)==420
    write_once(ROOT/"schedule.json",sched)
    dump(dest/"schedule.json",dict(before=before,**sched))
    print("jobs",len(jobs),"cached",len(dups),"ledger",before,flush=True)
    if mode=="dry": return
    if mode=="score":
        assert (R/"local_value.json").exists()
        loc=read(R/"local_value.json")
        assert loc["answers"]==sched["answers"] and loc["proceed"] is True
        assert sha(R/loc["review"])==loc["review_sha"]
        left=sum(j["key"] is not None and engine.last(j,C).get("scores") is None for j in jobs)
        assert left+before["calls_content"]<=JUDGE_CAP
        def batches(sc,refs):
            assert collect(sc,refs)==by
            for i in range(0,len(jobs),12):
                check()
                bad=sorted(C.glob("*.error"),key=lambda x:-x.stat().st_mtime)
                if len(bad)>=3 and time.time()-bad[2].stat().st_mtime<120:
                    print("backoff",i,flush=True)
                    time.sleep(124-(time.time()-bad[2].stat().st_mtime))
                yield str(i),jobs[i:i+12]
        engine.execute(ROOT,JUDGE_CAP,EXTRA,batches)
    audit(dest,sc,by,dups,before["calls_content"])

if __name__=="__main__":
    run(sys.argv[1],sys.argv[2],sys.argv[3:])
