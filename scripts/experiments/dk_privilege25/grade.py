"""Score deployment-only first answers with the pinned LongTutor grader and cache."""
import sys
from statistics import mean
from ..dk_teacher128 import grade as engine
from ..dk_teacher128.compare import ledger
from ..main24.baseline import METRICS
from ..main24.verify import check_predictions
from ..grounded42.judge import cache
from ..tutor_loss20.grade import arrange, replay, CFG
from ..opd_evolution_research import content_deck as deck
from . import R, J, CONTROL, DEV, read, rows, sha, dump, lines, hidden

D=R/"content"
C=D/"calls"

def grade(arm,job,tag):
    hidden()
    D.mkdir(exist_ok=True)
    out=R/tag
    out.mkdir()
    plan=read(R/"plan.json")
    assert plan["api_score"]==468 and plan["api_train"]==152 and plan["upstream"]==deck.UPSTREAM
    receipt=read(job/"verified.json")
    assert receipt["dev"]==140 and receipt["n"]==128 and receipt["steps"]==32
    assert sha(job/"payload/dev.jsonl")==sha(DEV) and receipt["first_replayed"]
    check_predictions(rows(job/"result/responses.jsonl"),rows(J/"baseline.jsonl"))
    sc,refs=deck.source()
    jobs=engine.bind(arm,sc,refs,job=job,directory=D,loader=lambda:(None,rows(DEV)))
    prior,pool=cache(sc,refs,[])
    for path in D.glob("*.jsonl"):
        if path.stem!=arm:
            for old in rows(path):
                pool.setdefault((old["id"],old["key"]),[]).append((C,old))
    for j in jobs:
        key=j["id"],j["key"]
        if key in prior:
            continue
        for folder,old in pool.get(key,[]):
            assert j["pred"]==old["pred"] and j["gold"]==old["gold"]
            record=replay(sc,old,folder)
            if record:
                prior[key]=record
                break
    requests,dup=arrange({arm:jobs},prior)
    dump(out/"plan.json",dict(arm=arm,source=receipt["sha"],order=[j["slot"] for j in requests],
                              reuse=dup,previous=ledger(C),cfg=CFG))
    print(arm,len(requests),len(dup),flush=True)
    def batches(sc,refs):
        assert jobs==engine.bind(arm,sc,refs,job=job,directory=D,loader=lambda:(None,rows(DEV)))
        yield arm,requests
    engine.execute(D,468,48,batches)
    results=[]
    for j in jobs:
        record=dup.get(j["slot"]) or replay(sc,j,C)
        if record:
            assert sha(record["source"])==record["sha"]
        results.append(dict(id=j["id"],key=j["key"],record=record,
                            scores=record["scores"] if record else None))
    lines(out/"scores.jsonl",results)
    values=[mean(x["scores"][k] for k in METRICS) for x in results if x["scores"]]
    summary=dict(arm=arm,n=len(values),mean=mean(values) if values else None,reused=len(dup),
                 path=str(job),scores=sha(out/"scores.jsonl"),total_scoring=ledger(C))
    dump(out/"verified.json",summary)
    print(summary)

if __name__=="__main__":
    arm,name,tag=sys.argv[1:]
    grade(arm, CONTROL if arm=="equal" else R/name,tag)
