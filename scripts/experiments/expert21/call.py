"""Windows-only pre-authorized, one claim per fit row. No SDK retries."""
import os
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from . import ROOT, MODEL, ENDPOINT, sha, rows, read, dump, job, material
from ..dk_teacher128 import hidden

PLAN = ROOT/"plan01"
JOB = "e17986674fec6d728830d746a5ef2ad7653704120d9a1938bac8436403f6aed2"
CALLS = ROOT/"calls01"


def load_jobs():
    v = read(PLAN/"verified.json")
    assert v["source"] == sha(PLAN.parent.parent.parent.parent/"scripts/experiments/expert21/__init__.py")
    assert v["jobs"] == JOB == sha(PLAN/"jobs.jsonl")
    jobs = rows(PLAN/"jobs.jsonl")
    assert jobs == [job(i,r) for i,r in enumerate(material())]
    assert len(jobs) == 128 and v["cap"] == 128
    return jobs


def submit(client, task, folder):
    i = task["i"]
    assert type(i) is int and 0 <= i < 128
    p = folder/f"{i:03}"
    if p.with_suffix(".claim").exists():
        return False
    args = dict(messages=task["messages"],model=MODEL,temperature=0,
        max_tokens=2048,extra_body={"thinking":{"type":"disabled"}})
    dump(p.with_suffix(".claim"),dict(i=i,endpoint=ENDPOINT,start=time.time(),jobs=JOB,**args))
    try:
        result = client.chat.completions.create(**args)
        dump(p.with_suffix(".json"),result.model_dump(mode="json"))
        assert result.model == MODEL
        print(i, result.choices[0].finish_reason, result.usage.total_tokens, flush=True)
        return True
    except Exception as exc:
        status = getattr(exc,"status_code",None)
        dump(p.with_suffix(".error"),dict(status=status,typ=type(exc).__name__))
        print(i, "error",status,type(exc).__name__,flush=True)
        if status in (401,403,429) or isinstance(exc,AssertionError):
            raise RuntimeError("gateway") from None
        return False


def worker(mode):
    from ..dk_teacher128.teacher import service,campus_connection
    hidden()
    jobs = load_jobs()
    if mode=="probe":
        CALLS.mkdir(exist_ok=False)
        jobs=jobs[:1]
    else:
        assert mode=="rest" and (CALLS/"000.json").is_file()
        assert read(CALLS/"000.json")["model"]==MODEL and read(CALLS/"000.claim")["jobs"]==JOB
        jobs=jobs[1:]
    client, g = service()
    assert g.url.rstrip("/")==ENDPOINT and g.model==MODEL and client.max_retries==0
    lock = threading.Lock()
    deadline = 0.
    def send(task):
        nonlocal deadline
        with lock:
            time.sleep(max(0,deadline-time.monotonic()))
            deadline=time.monotonic()+2.2
        return submit(client,task,CALLS)
    with campus_connection(), client, ThreadPoolExecutor(4) as pool:
        for i in range(0,len(jobs),8):
            list(pool.map(send,jobs[i:i+8]))
            assert len(list(CALLS.glob("*.error"))) < 6
    print("done",mode,len(list(CALLS.glob("*.claim"))))


def launch(mode, name):
    assert mode in ("probe","rest") and name.isalnum()
    out=ROOT/name
    out.mkdir(exist_ok=False)
    cmd=[sys.executable,"-B","-u","-X","utf8","-m","scripts.experiments.expert21.call","worker",mode]
    with (out/"run.log").open("xb") as f:
        proc = subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,"PYTHONHASHSEED":"0","PYTHONUTF8":"1"})
    dump(out/"start.json",dict(cmd=cmd,mode=mode,pid=proc.pid,job=JOB,script=sha(__file__)))
    print(proc.pid)


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="worker":
        worker(sys.argv[2])
    else:
        launch(*sys.argv[1:])
