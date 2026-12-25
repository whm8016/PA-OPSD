"""Use via the same hidden queue and transport as tutor_loss20."""
import json
import re
import shutil
import sys
from datetime import datetime
from . import R, SRC, C, ARMS, BASES, BASE, P, PINS, NOTES, PLAN, DRAFT, read, rows, sha, dump, lines
from .panel import inputs, bind, checks
from .measure import agreement, results


def log(job,step):
    with (job/"status.jsonl").open("a",encoding="utf8") as f:
        print(json.dumps(dict(step=step,at=datetime.now().astimezone().isoformat())),file=f)


def prepare(job,smoke):
    job.mkdir()
    log(job,"prepare")
    p=job/"payload"
    p.mkdir()
    data=bind()
    lines(job/"panel.jsonl",data)
    # No labels or explicit outcome flags are needed by the GPU.
    lines(p/"probes.jsonl",({k:x[k] for k in ("index","id","prompts","locations","seq")} for x in data))
    for f in (P/"code.zip",SRC/"gpu.py",SRC/"pressure.py"):
        shutil.copyfile(f,p/f.name)
    hashes={f.name:sha(f) for f in p.iterdir()}
    plan=dict(parent=BASE,seed=42,stage="probe",arm="critic",steps=0,smoke=smoke,sha=hashes,
              arms=list(ARMS),n=4 if smoke else 128,api=0)
    pins={q.as_posix():sha(q) for q in [*PINS,NOTES,PLAN,DRAFT,C/"returned.json",C/"verified.json"]}
    before=None
    if not smoke:
        options=[]
        for f in R.glob("pressure_smoke*/verified.json"):
            v=read(f)
            if (v["smoke"] and v["payload"]==hashes and v["parent"]==BASE and v["pins"]==pins and
                v["bind"]==sha(f.parent/"payload/bind.json") and v["panel"]==sha(job/"panel.jsonl")):
                options.append(f)
        assert options,"full replay requires an identical verified 4-person smoke test"
        f=max(options,key=lambda x:x.stat().st_mtime)
        before=dict(tag=f.parent.name,verified=sha(f))
    dump(p/"bind.json",plan)
    dump(job/"prepared.json",dict(bind=sha(p/"bind.json"),panel=sha(job/"panel.jsonl"),pins=pins,
         smoke_receipt=before,code={p.name:sha(p) for p in SRC.glob("*.py")}))
    print(job.name,plan["n"],"rows",sum(len({tuple(p) for p in x["prompts"].values()}) for x in data[:plan["n"]]),"unique prompts")
    log(job,"prepared")


def verify(job):
    log(job,"verify")
    p=job/"payload"
    cfg=read(p/"bind.json")
    ck=read(job/"prepared.json")
    assert ck["bind"]==sha(p/"bind.json") and ck["panel"]==sha(job/"panel.jsonl")
    assert all(sha(f)==h for f,h in ck["pins"].items())
    assert all(sha(p/f)==h for f,h in cfg["sha"].items())
    assert cfg["parent"]==BASE
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and ret["archive"]==sha(job/"return.tar")
    assert all(sha(job/f)==h for f,h in ret["files"].items())
    done=read(job/"result/done.json")
    assert done["api"]==done["steps"]==done["model_backward"]==0
    assert done["bind"]==ck["bind"] and done["scores"]==sha(job/"result/scores.jsonl")
    assert done["n"]==cfg["n"] and done["parent"]==BASE
    assert done["same_logits"] and done["causality"] and done["teacher_unchanged"]
    data=rows(job/"panel.jsonl")
    assert len(data)==128 and data==bind()
    assert [{k:x[k] for k in ("index","id","prompts","locations","seq")} for x in data]==rows(p/"probes.jsonl")
    n=cfg["n"]
    frames=rows(job/"result/scores.jsonl")
    if not cfg["smoke"]:
        note=ck["smoke_receipt"]
        smoke=R/note["tag"]
        assert note["verified"]==sha(smoke/"verified.json")
        assert frames[:4]==rows(smoke/"result/scores.jsonl")
    total=0
    checked=0
    records=[]
    archive,first,reviews=checks()
    prior_error=mean_error=0.
    for rec,x in zip(frames,data[:n],strict=True):
        records.append(agreement(rec,x))
        pid=x["id"]
        unique=len({tuple(p) for p in x["prompts"].values()})
        total+=unique
        checked+=unique*int(x["index"]<4 and bool(x["locations"]))
        for arm in ARMS:
            v=rec["values"][rec["values"][arm]["source"]]
            if arm in BASES:
                y=archive[(pid,arm)]
                assert y["prompt"]==x["prompts"][arm] and y["trajectory"]==x["seq"]
                worst=max(abs(a-b) for a,b in zip(y["sampled_logp"],v["logp"],strict=True))
                prior_error=max(prior_error,worst)
            val=None
            if arm=="joint" or (arm=="dk" and x["dk"]):
                val=first[pid]["variants"]["baseline" if arm=="joint" else "dk_old"]
            elif arm=="dk_hide" and x["dk"]:
                val=reviews[pid]["values"]["dk_redacted"]
            elif arm in ("own","own_hide") and x["own"]:
                val=reviews[pid]["values"]["self_open" if arm=="own" else "self_redacted"]
            if val is not None:
                assert val["prompt"]==x["prompts"][arm] and val["n"]==len(x["seq"])
                mean_error=max(mean_error,abs(v["mean_log"]-val["mean_log"]))
    assert done["forwards"]==4+total and done["detached_checks"]==checked>0
    print("maximum archived absolute error",prior_error,mean_error)
    assert prior_error<.002 and mean_error<.0002
    summary={"n":len(records)} if cfg["smoke"] else results(records)
    for f,t in [("summary.json",summary),("rows.jsonl",records)]:
        path=job/f
        if not path.exists():
            (lines if f.endswith(".jsonl") else dump)(path,t)
        assert (rows if f.endswith(".jsonl") else read)(path)==t
    dump(job/"verified.json",dict(n=n,smoke=cfg["smoke"],parent=BASE,payload=cfg["sha"],pins=ck["pins"],
        bind=ck["bind"],panel=ck["panel"],done=done,steps=0,api=0,checked=checked,max_per_token=prior_error,
        max_mean_log=mean_error,summary=sha(job/"summary.json"),data=sha(job/"rows.jsonl"),
        code={p.name:sha(p) for p in SRC.glob("*.py")}))
    log(job,"verified")


def main():
    cmd,tag,*args=sys.argv[1:]
    assert re.fullmatch("[a-z0-9_]+",tag)
    job=R/tag
    if cmd=="prepare":
        stage,size=args
        assert stage=="probe" and size in ("smoke","full")
        prepare(job,size=="smoke")
    elif cmd=="verify":
        verify(job)
    elif cmd=="local":
        job.mkdir()
        log(job,"local")
        data=inputs()
        lines(job/"panel_before_open_review.jsonl",data)
        dump(job/"verified.json",dict(n=len(data),first=sum(x["in_first"] for x in data),
            wrong_op=sum(x["in_op"] and x["label"]=="wrong" for x in data),
            plan=sha(PLAN),panel=sha(job/"panel_before_open_review.jsonl"),api=0,gpu=0,steps=0))
        log(job,"ok")
    else:
        raise ValueError(cmd)


if __name__=="__main__":
    main()
