"""Use the archived, audited, equal-position trainer on one locked 4090D."""
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime
from ..dk_teacher128.remote import connect, parent
from ..main24.verify import check_predictions, check_updates, encode, ids
from ..study_cards.math_teacher.ship import launch as queued
from . import (R, GPU, PORT, CONTROL, SOURCE, SRC, J, FIT, START, TEACHER,
               dump, rows, read, sha, now, hidden, with_demo, prepare)

def package(job, arm, short):
    cfg = read(SOURCE/"bind.json")
    plan = read(R/"plan.json")
    assert sha(SOURCE/"bind.json")==plan["source"] and sha(R/"demo.jsonl")==plan["demo"]
    assert cfg["start"]==START and cfg["teacher"]==TEACHER and cfg["opening_multiplier"]==1
    p=job/"payload"
    p.mkdir(parents=True)
    for name,digest in cfg["sha"].items():
        assert sha(SOURCE/name)==digest
        shutil.copyfile(SOURCE/name,p/name)
    if arm=="demo":
        assert rows(R/"demo.jsonl")==with_demo()
        shutil.copyfile(R/"demo.jsonl",p/"fit.jsonl")
    elif arm=="live":
        from .live import install
        install(p)
    else:
        raise ValueError(arm)
    cfg.update(uuid=GPU, plan=sha(R/"plan.json"), smoke=short, intervention=arm,
               sha={f.name:sha(f) for f in sorted(p.iterdir())})
    dump(p/"bind.json",cfg)

def verify(job):
    p=job/"payload"
    b=read(p/"bind.json")
    assert b["plan"]==sha(R/"plan.json") and b["uuid"]==GPU
    assert all(sha(p/k)==v for k,v in b["sha"].items())
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and sha(job/"return.tar")==ret["archive"]
    assert all(sha(job/k)==v for k,v in ret["files"].items())
    out=job/"result"
    d=read(out/"done.json")
    assert d["reload"] and d["teacher"]==TEACHER and d["parent"]==START
    short=b["smoke"]
    n,m=(4,4) if short else (128,140)
    assert d["smoke"]==short and d["steps"]==n//4 and d["seed"]==42 and d["lr"]==5e-5
    assert d["params"]==392 and d["weight_decay"]==0 and d["tokenizer_eos"]==151645
    changes=check_updates(job,d)
    ref=rows(J/"baseline.jsonl")[:m]
    if short:
        prev=rows(out/"before.jsonl")
        check_predictions(prev,ref)
        assert all(x["tokens"]==y["tokens"] for x,y in zip(prev,ref,strict=True))
    else:
        pilot=R/job.name.replace("_fit","_smoke")
        assert read(pilot/"payload/bind.json")==dict(b,smoke=True)
        assert read(pilot/"result/step1.json")==read(out/"step1.json")
    actual=rows(out/"responses.jsonl")
    diag=check_predictions(actual,ref)
    roll=rows(out/"rollouts.jsonl")
    steps=rows(out/"steps.jsonl")
    assert len(steps)==n//4 and len(roll)==n
    assert all(s["batch"]==i+1 and s["updated"] and s["base_equal"] and
               0<s["grad"]<math.inf and 0<s["logit_delta"]<math.inf for i,s in enumerate(steps))
    if b["intervention"]=="live":
        from .live import reconstruct
        source=reconstruct(job,roll)
    else:
        source=with_demo()[:n]
    old=rows(CONTROL/"result/rollouts.jsonl")
    for i,(x,y,z) in enumerate(zip(source,roll,old[:n],strict=True)):
        assert x["id"]==y["id"]==z["id"]
        assert y["prompt"]==encode(x["public"])==z["prompt"] and y["teacher"]==encode(x["teacher"])
        assert y["gold"]==z["gold"]==ids(x["content"])+[151645]
        assert y["input_shift_verified"] and y["offsets"]==[len(y["prompt"])-1,len(y["teacher"])-1]
        assert y["kl_range"]==[0,len(y["tokens"])] and 0<len(y["tokens"])<=192
        assert y["ce_error"]<.012 and y["kl_error"]<.012 and abs(y["weight"]-.5)<=2**-24
        assert y["loss"]==y["ce"]+y["weight"]*y["kl"] and math.isfinite(y["loss"])
        assert all(0<max(y[k])<math.inf for k in ["ce_gradient","kl_gradient"])
        if i<4:
            assert y["tokens"]==z["tokens"] and y["ce_gradient"]==z["ce_gradient"]
    result=dict(**changes, n=n, dev=m, steps=len(steps), student=d["student"], teacher=d["teacher"],
        start=d["parent"], seed=d["seed"], seconds=d["seconds"], first_replayed=not short,
        notes=sum(x["teacher"]!=y["teacher"] for x,y in zip(roll,old[:n],strict=True)),
        grad_min=min(s["grad"] for s in steps), diagnosis=diag, sha=sha(out/"responses.jsonl"),
        ce=sum(len(t["gold"]) for t in roll),kl=sum(len(t["tokens"]) for t in roll),
        ce_nonzero=sum(v>0 for t in roll for v in t["ce_gradient"]),
        kl_nonzero=sum(v>0 for t in roll for v in t["kl_gradient"]), verified=now())
    if not (job/"verified.json").exists():
        dump(job/"verified.json",result)
    else:
        check=read(job/"verified.json")
        assert dict(check,verified=result["verified"])==result
    print("verified",job.name,n,m,changes,flush=True)

def dispatch(arm,number):
    hidden()
    assert arm in ("demo","live") and number.isdigit()
    ctl=connect(R,PORT,GPU)
    s=ctl.ship
    print("queue",ctl.queue(),flush=True)
    for phase in ("smoke","fit"):
        job=R/f"{arm}_{phase}{number}"
        if not job.exists():
            package(job,arm,phase=="smoke")
        if phase=="fit":
            pilot=R/f"{arm}_smoke{number}"
            assert read(pilot/"verified.json")["steps"]==1
            assert read(pilot/"payload/bind.json")==dict(read(job/"payload/bind.json"),smoke=True)
        dest=s.WHERE+"/"+job.name
        if not (job/"launched.json").exists():
            cmd=f"env OPSD_EXPECTED_CARD={GPU} {s.PY} -B -u deterministic.py {s.MODEL} {parent} {ctl.adapter}"
            assert queued(job,job/"payload",cmd,7200,wait_card=GPU)==dest
        ticket=read(job/"launched.json")
        assert ticket["remote"]==dest and ticket["sha"]==sha(job/"send.tgz")
        print("submitted",job.name,now(),flush=True)
        if not (job/"returned.json").exists():
            if arm=="live":
                from .live import serve
                serve(job,s,dest)
            s.collect(job,dest,22000)
        verify(job)

def start(module,*args):
    path=R/(datetime.now().strftime("%H%M%S_%f")+"_"+module+".log")
    with path.open("xb") as out:
        p=subprocess.Popen([sys.executable,"-B","-u","-X","utf8","-m",__package__+"."+module,*args],
            stdin=subprocess.DEVNULL, stdout=out,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,"PYTHONHASHSEED":"0"})
    dump(path.with_suffix(".json"),dict(pid=p.pid,args=args,log=str(path),start=now()))
    print(p.pid,path)

if __name__=="__main__":
    op,*args=sys.argv[1:]
    if op=="init":
        prepare()
    elif op=="start":
        start(*args)
    else:
        dispatch(op,*args)
