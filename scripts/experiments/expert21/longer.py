"""Claim only unissued tail rows. The first process skips all existing claims."""
import os
import time
import threading
import sys
import subprocess
from concurrent.futures import ThreadPoolExecutor
from .call import ROOT, JOB, CALLS, ENDPOINT, MODEL, load_jobs, hidden, sha, dump, read

RUN=ROOT/"tail01"


def reserve(first):
    assert 0 < first < 128
    jobs=load_jobs()
    RUN.mkdir()
    for t in jobs[first:]:
        p=CALLS/f"{t['i']:03}.claim"
        assert not p.exists()
        dump(p,dict(i=t["i"],endpoint=ENDPOINT,reserved=time.time(),jobs=JOB,owner=RUN.name,
                    messages=t["messages"],model=MODEL,temperature=0,
                    max_tokens=6144,extra_body={"thinking":{"type":"disabled"}}))
    dump(RUN/"plan.json",dict(first=first,last=127,reason="2048 completions truncated with empty content",
                                started=time.time(),jobs=JOB,sha=sha(__file__)))
    print('reserved',first,127)


def send():
    from ..dk_teacher128.teacher import service,campus_connection
    hidden()
    jobs=load_jobs()
    v=read(RUN/"plan.json")
    assert v["sha"]==sha(__file__) and v["jobs"]==JOB
    first=v["first"]
    stop=time.monotonic()+900
    while not all((CALLS/f"{i:03}.json").exists() or (CALLS/f"{i:03}.error").exists() for i in range(first)):
        time.sleep(2)
        assert time.monotonic() < stop
    lock=threading.Lock()
    deadline=0.
    client,g=service()
    assert g.url.rstrip("/")==ENDPOINT and g.model==MODEL and client.max_retries==0
    def do(i):
        nonlocal deadline
        p=CALLS/f"{i:03}"
        data=read(p.with_suffix(".claim"))
        assert data["owner"]==RUN.name and data["i"]==i and data["jobs"]==JOB and data["endpoint"]==ENDPOINT
        assert data["model"]==MODEL and data["messages"]==jobs[i]["messages"]
        assert data["max_tokens"]==6144 and data["temperature"]==0
        args={k:data[k] for k in ("messages","model","temperature","max_tokens","extra_body")}
        if p.with_suffix(".sent").exists():
            return
        assert not p.with_suffix(".json").exists() and not p.with_suffix(".error").exists()
        with lock:
            time.sleep(max(0,deadline-time.monotonic()))
            deadline=time.monotonic()+2.2
        dump(p.with_suffix(".sent"),dict(start=time.time(),claim=sha(p.with_suffix(".claim"))))
        try:
            result=client.chat.completions.create(**args)
            dump(p.with_suffix(".json"),result.model_dump(mode="json"))
            assert result.model==MODEL
            print(i,result.choices[0].finish_reason,result.usage.total_tokens,flush=True)
        except Exception as e:
            status=getattr(e,"status_code",None)
            dump(p.with_suffix(".error"),dict(status=status,typ=type(e).__name__))
            print(i,"error",status,type(e).__name__,flush=True)
            if status in (401,403,429) or isinstance(e,AssertionError):
                raise RuntimeError("gateway") from None
    with campus_connection(), client,ThreadPoolExecutor(4) as pool:
        for k in range(first,128,12):
            list(pool.map(do,range(k,min(128,k+12))))
            assert len(list(CALLS.glob("*.error"))) < 6
    print('tail complete',len(list(CALLS.glob("*.json"))))


if __name__=="__main__":
    assert __debug__
    if sys.argv[1]=="worker":
        send()
    elif sys.argv[1]=="reserve":
        reserve(int(sys.argv[2]))
    elif sys.argv[1]=="launch":
        procdir=ROOT/sys.argv[2]
        assert sys.argv[2].isalnum()
        procdir.mkdir()
        cmd=[sys.executable,"-B","-u","-X","utf8","-m",__spec__.name,"worker"]
        with (procdir/"run.log").open("xb") as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,"PYTHONHASHSEED":"0","PYTHONUTF8":"1"})
        dump(procdir/"start.json",dict(pid=proc.pid,cmd=cmd,job=JOB,script=sha(__file__)))
        print(proc.pid)
