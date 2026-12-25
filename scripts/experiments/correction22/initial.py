"""Check the untouched 420-SFT public answers before blind reading alongside the three recipes."""
import sys
from . import O,BASE,P,R,DK,read,rows,sha,dump,hidden
from .panel import get_plan
from ..tutor_loss20.history_review import verified

JOB=O/"tutor_transfer20_20261220_r1/initial01"
DIGEST="6408a14903f93c99b57827bc47c71a6663f41b47f04babaa6e7b758b90808302"
FROZEN="492971f6d8560767a41f54c4e711dd51c6f52972d485dd98baf67f726bcf39f4"
AUDIT="e8a31f04616ab788bfd258f2cc300998838ef3cdccf5b8855f72948f7a9f69d4"

def align(a,b):
    assert len(a)==len(b)==140
    for x,y in zip(a,b,strict=True):
        assert (x["id"],x["prediction"],x["prompt"])==(y["id"],y["prediction"],y["prompt"])

def original():
    plan=get_plan()
    a,c=verified(JOB)
    p=JOB/"payload"
    cfg=read(p/"bind.json")
    v=read(JOB/"verified.json")
    d=read(JOB/"result/done.json")
    score=read(JOB/"audit.json")
    assert sha(p/"bind.json")==FROZEN==v["bind"]==read(JOB/"prepared.json")["bind"]
    assert sha(JOB/"audit.json")==AUDIT and c["user_file"]==DIGEST==score["sha"]
    assert all(sha(p/k)==h for k,h in cfg["sha"].items())
    assert all(sha(JOB/k)==h for k,h in read(JOB/"returned.json")["files"].items())
    assert sha(p/"code.zip")==sha(P/"code.zip") and cfg["revision"]==plan["revision"] and cfg["seed"]==plan["seed"]
    assert not cfg["seal"] and not cfg["smoke"] and cfg["treatment"]=="initial"
    assert cfg["parent"]==score["student"]==BASE and v["model"]==[BASE]
    assert d["evaluated"] and d["parameters_unchanged"] and d["arms"]==[
          dict(key="sft",adapter=BASE,file=sha(JOB/"result/sft.jsonl"),n=140)]
    assert all(z["steps"]==z["api"]==0 for z in (d,cfg,v,score))
    assert dict(batch=score["batch"],greedy=score["greedy"],cap=score["limit"])==plan["deployment"]
    assert all(len(x["tokens"])<=score["limit"] for x in a)
    assert score["cap"]==sum(len(x["tokens"])==score["limit"] for x in a)
    assert score["empty"]==sum(not x["content"].strip() for x in a)
    assert [x["id"] for x in a]==plan["dev"]
    align(a,rows(DK/"demo01/result/responses.jsonl"))
    return a,dict(source=str(JOB),**c,bind=FROZEN,audit=AUDIT,manifest=sha(R/"plan.json"),
        parent=BASE,steps=0,api=0,n=len(a),qid=v["qids"],seed=cfg["seed"],deployment=plan["deployment"],
        diagnosis=score["diagnosis_fixed_offline"],empty=score["empty"],capped=score["cap"])

if __name__=="__main__":
    hidden()
    tag=sys.argv[1];assert tag.isalnum()
    dest=R/tag;dest.mkdir()
    a,meta=original()
    from ..tutor_loss20.history_review import scan,DEV,OFFICIAL,PINS
    assert sha(DEV)==PINS[DEV]==sha(P/"dev.jsonl") and sha(OFFICIAL)==PINS[OFFICIAL]
    for x,y,u in zip(rows(DEV),a,rows(OFFICIAL),strict=True):
        scan(x,y,u)
    dump(dest/"verified.json",meta)
    print(tag,meta["n"],meta["capped"],meta["steps"],meta["api"])
