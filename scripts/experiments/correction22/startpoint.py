"""Supplemental matched-input 420 SFT grading after closing all original calls."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from . import R,P,O,BASE,read,rows,sha,dump,lines,hidden,qid,header
from .initial import original,align
from .grade import deck,engine,check,CFG,get_plan,replay,arrange,write_once,fit_jobs
from .compare import grades,matrix,describe,contrast,ledger
from .broker import exclusive
from ..opd_evolution_research.adaptive.policy import KEYS

LEGACY=O/"matched420_bupt_20261215_r1"
OUT=R/"starting"
C=OUT/"calls"
RULE=R/"起点评分约定.md"
FIXED={
    "grade.py":"ecf223ca4a444481e89fbdb9327c8b81e5cd0fa1d55d681a4a18c710438d6111",
    "sft420/generate/responses.jsonl":"664e86cda57f2d48c1bdd9e63bc00f8f2f07236c65047043a4be923abd039d58",
    "sft420/generate/config.json":"0d0519d3edc6eb0dd6c430ae246ccbad049ffcd6e5ee3648cad4b181b20e65f3",
    "sft420/evaluation/config.json":"8f2f8c14e833247aa66ff964562cfeb016085b658c37c164a76f0d046a19bd97",
    "sft420/evaluation/calls.jsonl":"2ba475709617cb181f0eb5c509f5a21e80024a2b07501c51ca49f53e72b3fcba",
    "sft420/evaluation/scores.jsonl":"1e87c70778db3872255f52473d0b6a074c647acbcbfbfc953f7b8c8ea4ef5ad4",
    "sft420/evaluation/failures.jsonl":"4b7bce24a61fd2392367d0682ce129eff90ee8d7d941c648fea66ff3d453f6bd"}
CLOSED={"main01":"332cc253cb581b30c82108135e368e76dbba3a4a8ff36639899f1ee52ec0260c",
        "scores01":"ac11f0fc50cbdccbbe0bead3f1fa2e67e3793319449fa3cdd0e96a7cacedbcb1",
        "initial01":"91cb41179561c87d9b503d05b95ff285125bb700d933488f9b62babe2ae22800"}
CAP,EXTRA=120,4

def enforce(main,total,repeat):
    assert main==(376,420) and 0<=repeat<=total<=CAP and repeat<=EXTRA
    assert total-repeat<=116 and sum(main)+CAP==916
    return sum(main)+total

def guard():
    assert all(sha(R/k/"verified.json")==h for k,h in CLOSED.items())
    base=check()
    assert base==read(R/"main01/verified.json")["source"]
    assert sha(R/"scores01/verified.json")==read(R/"main01/verified.json")["sha"]
    return enforce((base["total"],base["calls_content"]),*engine.budget(C))

def same(a,b):
    return all(a[k]==b[k] for k in ("id","prompt","prediction","content","tokens"))

def legacy(first,by,sc):
    assert all(sha(LEGACY/f)==h for f,h in FIXED.items())
    root=LEGACY/"sft420"
    ev=root/"evaluation"
    cfg=read(ev/"config.json")
    assert cfg["sha256"]["sft420"]==sha(root/"generate/responses.jsonl")
    assert cfg["ids"]==[r["id"] for r in first] and cfg["thinking"]=="disabled"
    for old,cur in (("judge","model"),("endpoint","url"),("gold","gold"),("scorer","sha"),
                    ("upstream","commit"),("temperature","temperature"),("max_tokens","max_tokens")):
        assert cfg[old]==CFG[cur]
    gen=read(root/"generate/config.json")
    assert gen["greedy"] and gen["adapter_sha256"]==BASE and gen["max_new_tokens"]==192
    assert gen["batch_size"]==4 and gen["base_revision"]==get_plan()["revision"]
    old=rows(root/"generate/responses.jsonl")
    results=[r for r in rows(ev/"scores.jsonl") if r["arm"]=="sft420"]
    lookup={r["id"]:r for r in results}
    calls=rows(ev/"calls.jsonl")
    assert len(results)==len(lookup)==140 and all(c["model"]==CFG["model"] for c in calls)
    ids=Counter(c["id"] for c in calls if c["arm"]=="sft420")
    fail=Counter(c["id"] for c in rows(ev/"failures.jsonl") if c["arm"]=="sft420")
    assert ids==Counter(cfg["ids"])+fail
    cached={}
    checked=[]
    for i,(a,b,j) in enumerate(zip(first,old,by,strict=True)):
        assert a["id"]==b["id"]==j["id"]
        ok=same(a,b)
        checked.append(dict(i=i,id=j["id"],prompt=a["prompt"]==b["prompt"],prediction=a["prediction"]==b["prediction"],
                         tokens=a["tokens"]==b["tokens"],content=a["content"]==b["content"],full=ok))
        if not ok:continue
        key=deck.bind(sc,sc._norm_text(b["content"]),j["gold"])
        v=lookup[b["id"]]
        assert key==j["key"] and key and v.get("reason") and set(v["content_scores"])==set(KEYS)
        cached[j["id"],key]=dict(source=(ev/"scores.jsonl").as_posix(),sha=FIXED["sft420/evaluation/scores.jsonl"],
                 scores=v["content_scores"],arm="sft420",id=j["id"],key=key,reason=v["reason"],raw_saved=False)
    assert len(cached)==24 and sum(x["prompt"] for x in checked)==138
    return cached,checked

def prepare(dest):
    count=guard()
    first,aux=original()
    assert aux==read(R/"initial01/verified.json")
    assert aux["deployment"]==dict(batch=12,greedy=True,cap=192)
    prior=grades(R/"scores01")
    jobs=fit_jobs(["mix_fit02","ce_fit02","kl_fit02"])
    for a,f in jobs.items():
        align(first,rows(f/"result/responses.jsonl"))
        assert [r["id"] for r in prior[a]]==[r["id"] for r in first]
    sc,refs=deck.source()
    ref={r["_key"]:r for r in refs}
    alljobs=[]
    for i,r in enumerate(first):
        pred=sc._norm_text(r["content"])
        gold=sc._norm_text(ref[r["id"]]["content"])
        alljobs.append(dict(id=r["id"],arm="sft",slot=f"sft_{i:03}",pred=pred,gold=gold,key=deck.bind(sc,pred,gold)))
    assert len(alljobs)==len(ref)==140 and all(j["key"] for j in alljobs)
    cache,detail=legacy(first,alljobs,sc)
    pending,reuse=arrange({"sft":alljobs},cache)
    assert len(pending)==116 and len(reuse)==24
    assert all("source" in z for z in reuse.values())
    assert not ({(x["id"],x["key"]) for vs in prior.values() for x in vs}
            & {(j["id"],j["key"]) for j in pending})
    OUT.mkdir(exist_ok=True)
    lines(dest/"alignment.jsonl",detail)
    lines(dest/"sft.jsonl",alljobs)
    memo=dict(program=sha(Path(__file__)),
              prior=CLOSED,legacy=FIXED,protocol=sha(RULE),cfg=CFG,seed=42,assigned=CAP,extra=EXTRA,
              alignment=sha(dest/"alignment.jsonl"),jobs=sha(dest/"sft.jsonl"),order=[j["slot"] for j in pending],
              cached=reuse,first=aux["user_file"],main=796)
    write_once(OUT/"schedule.json",memo)
    dump(dest/"schedule.json",memo)
    print("before",count,"reuse",len(reuse),"otherwise",len(pending),flush=True)
    return sc,alljobs,pending,reuse,prior

def finalize(dest,sc,alljobs,pending,reuse,prior):
    count=guard()
    assert read(OUT/"config.json")==dict(**CFG,authorized=CAP,extra_cap=EXTRA)
    claims=sorted((read(f) for f in C.glob("*.claim")),key=lambda t:t["seq"])
    slots={j["slot"]:j["key"] for j in pending}
    assert [r["seq"] for r in claims]==list(range(1,len(claims)+1))
    assert set(slots)=={r["slot"] for r in claims}
    assert all(slots[r["slot"]]==r["key"] and r["model"]==CFG["model"] for r in claims)
    out=[]
    for index,j in enumerate(alljobs):
        src=reuse.get(j["slot"]) or replay(sc,j,C)
        out.append(dict(index=index,id=j["id"],slot=j["slot"],key=j["key"],
              scores=src["scores"] if src else None,record=src,reused=j["slot"] in reuse))
    lines(dest/"records.jsonl",out)
    dev=rows(P/"dev.jsonl")
    assert [r["id"] for r in dev]==[r["id"] for r in out]
    img=np.array(["image_" in header(t) for t in dev])
    assert int(img.sum())==54 and len({qid(r) for r in dev})==92
    metrics={}
    main=read(R/"main01/verified.json")
    for k,mask in (("all",np.ones(140,dtype=bool)),("text",~img),("image",img)):
        qs=[qid(row) for row,keep in zip(dev,mask,strict=True) if keep]
        x=matrix(out)[mask]
        ys={a:matrix(v)[mask] for a,v in prior.items()}
        assert all(describe(z)==main["metrics"][k]["arms"][a] for a,z in ys.items())
        metrics[k]=dict(sft=describe(x),differences={a:contrast(z,x,qs) for a,z in ys.items()})
    services={**main["services"],"starting/calls":ledger(C)}
    assert all(ledger(R/k)==v for k,v in services.items())
    assert sum(v["claims"] for v in services.values())==count==guard()
    usage=sum((Counter(x["usage"]) for x in services.values()),Counter())
    result=dict(config=CFG,scheduled=sha(dest/"schedule.json"),source=CLOSED,n=140,steps=0,dev=140,
                scores=sha(dest/"records.jsonl"),reused=len(reuse),total=count,additional=len(claims),
                retries=len(claims)-len(slots),usage=dict(usage),services=services,metrics=metrics)
    dump(dest/"verified.json",result)
    print("total",count,"baseline",metrics["all"]["sft"]["mean"])
    print({a:v["mean4"] for a,v in metrics["all"]["differences"].items()})

def run(mode,tag):
    hidden()
    assert mode in ("dry","score","post") and tag.isalnum()
    dest=R/tag
    dest.mkdir()
    with exclusive():
        sc,alljobs,pending,reuse,prior=prepare(dest)
        if mode=="dry":return
        assert sha(dest/"schedule.json")==sha(R/"startdry01/schedule.json")
        if mode=="score":
            def batches(_sc,_refs):
                for i in range(0,len(pending),12):
                    guard()
                    yield str(i),pending[i:i+12]
            engine.execute(OUT,CAP,EXTRA,batches)
        finalize(dest,sc,alljobs,pending,reuse,prior)
if __name__=="__main__":
    run(*sys.argv[1:])
