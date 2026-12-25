"""Resume on the reallocated 4090 D using the confirmed account and the old shared drive."""
from contextlib import contextmanager
import inspect
import os
import re
import subprocess
import sys
from unittest.mock import patch

from . import R, HERE, UUID, dump, hidden, now, read, rows, sha, verify_plan
from . import run, execute
from ..skill_evolution import transfer

PORT = 21647
GPU = "GPU-4ed11dec-763a-5290-a599-35ee2e0e4faf"
ROOT = R/"rejoin01"
FILES = {
    "21647.json":"cba90a0211685c152021414cd4a3e507c1993fd9bf6b14ac6a73906ea882e786",
    "21592.json":"ef83301358db46c714bf961d1e83be0bb816b26edea6080ec3c2f48e0a28d8b8",
}
LOST = ("equal_smoke01","probe_smoke01")
NAME = re.compile(r"(equal|feedback|local|fast)_(smoke|fit)0[2-9]")


def records():
    old=read(R/"access01/verified.json")
    assert old["uuid"]==UUID!=GPU and old["port"]==21592
    assert old["transport"]==sha(transfer.__file__) and old["start"]==sha(HERE/"start.py")
    assert old["queue_code"]==sha(inspect.getsourcefile(run.queued))
    assert old["plan"]==sha(R/"plan.json")
    for f,h in FILES.items():
        assert sha(ROOT/f)==h
        witness=read(ROOT/f)
        assert witness["port"]==int(f[:5]) and witness["uuid"]!=UUID
        if witness["port"]==PORT:
            assert witness["uuid"]==GPU
        report=witness["reply"]
        assert witness["uuid"] in report and report.count("queued\n")==2
        assert all(v not in report for v in ("acquired","RUNNING","HAS_RESULTS"))
        for name in LOST:
            job=R/name
            receipt=read(job/"launched.json")
            assert receipt["remote"]=="opsd-bupt/runs/adaptive_"+R.name+"/"+name
            assert read(job/"payload/bind.json")["uuid"]==UUID
            assert not any((job/s).exists() for s in ("returned.json","verified.json","result","return.tar"))
            assert sha(job/"send.tgz")==receipt["sha"]
            for path in (job/"send.tgz",job/"payload/launch.sh",job/"payload/bind.json"):
                assert sha(path)+"  "+path.name+"\n" in report
            pid=int(receipt["receipt"].splitlines()[-1])
            assert f"\n{pid}\nqueued\n" in report
    return dict(plan=sha(R/"plan.json"),prior=UUID,current=GPU,port=PORT,records=FILES,
                unavailable=list(LOST),local_stop=sha(R/"deskequal_smoke62/queue_stopped.json"),api=0)


def gate():
    d=R/"access02"
    proof=records()
    assert read(d/"recovery.json")==proof
    x=read(d/"verified.json")
    old=read(R/"access01/verified.json")
    for k in ("plan","base","transport","queue_code","start"):
        assert old[k]==x[k]
    assert not x["console"] and x["uuid"]==GPU and x["port"]==PORT
    assert all(y["exit"]==0 and y["flags"] & 0x08000000 for y in x["calls"])
    assert {y["program"] for y in x["calls"]}=={"ssh","scp"}
    return proof


def ticket(job):
    """Bind the original launcher to the new physical device, never to a laptop run."""
    assert NAME.fullmatch(job.name)
    gate()
    access=read(job/"device.json")
    b=job/"payload/bind.json"
    expected=read(b)
    assert access["uuid"]==expected["uuid"]==GPU and access["bind"]==sha(b)
    s=read(job/"launched.json")
    assert s["command"].startswith("env OPSD_EXPECTED_CARD="+GPU+" ")
    assert s["sha"]==sha(job/"send.tgz")
    launch=(job/"payload/launch.sh").read_text("utf8")
    assert launch.count("flock ")==3 and "AUTO_POWEROFF=0" in launch and "shutdown" not in launch
    assert "experiment-"+GPU+".lock" in launch and ".math_teacher_1218_"+GPU+".lock" in launch
    assert ".main24_worker_"+GPU+".lock" in launch and s["command"] in launch
    assert UUID not in launch
    return expected


def per_card():
    """Keep both shared scheduler locks. Scope the legacy third check to this device too."""
    src=inspect.getsource(run.queued)
    assert src.count(".math_teacher_1218.lock")==1
    modified=src.replace(".math_teacher_1218.lock",".main24_worker_"+GPU+".lock")
    assert modified.count("flock ")==3 and "flock -n 9" in modified
    scope=run.queued.__globals__.copy()
    exec(compile(modified,"<main24_device_guard>","exec"),scope)
    return scope["launch"]


@contextmanager
def bound():
    with patch.object(run,"UUID",GPU),patch.object(run,"PORT",PORT),patch.object(execute,"UUID",GPU):
        yield


def dispatch(action,*args):
    hidden()
    verify_plan()
    proof=records()
    if action=="check":
        assert not args
        with bound():
            run.check("access02")
        dump(R/"access02/recovery.json",proof)
        gate()
        return
    gate()
    assert action in ("runs","status","idle")
    if action=="runs":
        assert args and all(NAME.fullmatch(n) for n in args)
    else:
        assert len(args)==1 and re.fullmatch("[a-z]+[0-9]{2}",args[0])
    with bound():
        ctl=run.session()
        a=rows(R/"access.jsonl")[-1]
        assert a["port"]==PORT and a["uuid"]==GPU and a["roundtrip"]
        if action=="status":
            d=R/args[0]
            d.mkdir()
            dump(d/"status.json",run.status(ctl))
            return
        if action=="idle":
            from . import finish
            with patch.object(finish,"UUID",GPU),patch.object(finish,"PORT",PORT):
                finish.finish(ctl,args[0],interrupted=LOST)
            return
        with patch.object(execute,"queued",per_card()):
            for name in args:
                if name.startswith("fast_"):
                    from . import remote_fast
                    remote_fast.run(ctl,name)
                else:
                    execute.run(ctl,name)
                ticket(R/name)


def start(args):
    assert args and args[0] in ("check","runs","status","idle")
    stamp=now()[11:26].replace(":","").replace(".","")+"_rejoin"
    log=R/(stamp+".log")
    cmd=[sys.executable,"-B","-u","-X","utf8","-m",__package__+".rejoin","child",*args]
    env={**os.environ,"PYTHONHASHSEED":"0","PYTHONUTF8":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
    env={k:v for k,v in env.items() if "API_KEY" not in k and not k.endswith("_TOKEN")}
    with log.open("xb") as f:
        p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW,env=env)
    dump(log.with_suffix(".start.json"),dict(pid=p.pid,args=args,when=now(),hidden=True,api=0,
        sources={k:sha(HERE/k) for k in ("execute.py","rejoin.py","run.py","verify.py","learn.py")}))
    print(p.pid,log)


if __name__=="__main__":
    if sys.argv[1]=="child":
        dispatch(*sys.argv[2:])
    else:
        start(sys.argv[1:])
