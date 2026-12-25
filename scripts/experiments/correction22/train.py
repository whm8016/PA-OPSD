"""Single process per GPU. A matched review is transported separately from model code."""
import sys,re,time,json,os,traceback,threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from . import R,P,SRC,PORT,UUID,BASE,hidden,dump,sha,read,rows,transport
from .data import check_job
from .broker import Reviewer,safe
from .approval import answers
from .edit import digest,job as task
from .launch import run
from ..expert21 import prompt

def local_checks(folder,n,docs,db,cfg):
    assert docs["bind"]==digest(cfg) and docs["step"]==n and docs["seed"]==42+4*(n-1) and docs["stage"]==cfg["key"]
    assert len(docs["queries"])==4 and re.fullmatch("[a-f0-9]{64}",docs["student"])
    tasks=[]
    for i,q in enumerate(docs["queries"],start=4*(n-1)):
        x=db[i]
        assert q["id"]==x["id"] and q["i"]==i and q["prompt"]==prompt(x["public"])
        t=task(x,q["tokens"],i)
        assert t["binding"]==q["binding"]
        tasks.append(t)
    return tasks

def get_wire(s,dest,n,watch):
    cmd=(s.identity()+f"cd {dest}; f=result/wire/{n:02d}.ask; "+
         'if test -s "$f"; then cat "$f"; elif test -f exitcode; then echo CLOSED; else echo WAIT; fi')
    while not watch.done():
        try:v=s.ssh(cmd).strip()
        except RuntimeError as e:
            print("poll retry",n,type(e).__name__,flush=True)
            time.sleep(5)
            continue
        if v=="CLOSED":return None
        if v=="WAIT":
            time.sleep(2); continue
        return json.loads(v)
    return None

def put_wire(s,dest,n,path):
    name=f"{dest}/result/wire/{n:02d}"
    h=sha(path)
    assert re.fullmatch(r"opsd-bupt/runs/correction22_20261220_r1/[a-z0-9_]+/result/wire/[0-9]+",name)
    cmd=s.identity()+f"""if test -f {name}.reply; then echo '{h}  {name}.reply' | sha256sum -c -; else
    echo '{h}  {name}.tmp' | sha256sum -c -
    mv {name}.tmp {name}.reply
fi"""
    for attempt in range(4):
        try:
            if "OK" in s.ssh(s.identity()+f"if test -s {name}.reply;then echo '{h}  {name}.reply' | sha256sum -c -; fi"):return
            s.scp(path,s.host+":"+name+".tmp")
            assert "OK" in s.ssh(cmd)
            return
        except RuntimeError:
            if attempt==3:raise
            time.sleep(4)

def serve(job,cfg,s,watch):
    db=rows(P/"fit.jsonl")
    while not (job/"launched.json").exists() and not watch.done():
        time.sleep(1)
    if watch.done():return
    dest=read(job/"launched.json")["remote"]
    assert dest==s.WHERE+"/"+job.name
    with Reviewer() as agent:
        for n in range(1,2 if cfg["smoke"] else 33):
            d=job/"live"/f"{n:02d}"
            if (d/"sent.json").exists():continue
            docs=get_wire(s,dest,n,watch)
            if docs is None:return
            d.mkdir(parents=True,exist_ok=True)
            if not (d/"request.json").exists():dump(d/"request.json",docs)
            assert read(d/"request.json")==docs
            tasks=local_checks(d,n,docs,db,cfg)
            if n==1:
                identical=tasks==read(R/"reviewcheck01/tasks.json")
                print("matches archived first step",identical,flush=True)
            reviews=agent.review(tasks,d)
            ready=answers(tasks,reviews,db)
            if ready is None:
                print("review pending",job.name,n,flush=True)
                first=time.monotonic()
                while ready is None:
                    if watch.done():return
                    assert time.monotonic()-first<1450
                    time.sleep(1)
                    ready=answers(tasks,reviews,db)
            receipt=dict(request=digest(docs),sha=digest(ready),answers=ready)
            if not (d/"reply.json").exists():dump(d/"reply.json",receipt)
            assert read(d/"reply.json")==receipt
            put_wire(s,dest,n,d/"reply.json")
            dump(d/"sent.json",dict(request=receipt["request"],reply=sha(d/"reply.json"),issued=safe(),
                 accepted=sum(x["accepted"] for x in ready),at=time.time()))
            print("delivered",job.name,n,sum(x["accepted"] for x in ready),safe(),flush=True)

def one(tag):
    job=R/tag
    cfg=check_job(job)
    remote,batch=transport()
    s=remote.bind(R)
    print("launching",tag,PORT,flush=True)
    with ThreadPoolExecutor(1) as executor:
        watch=executor.submit(run,job,18000)
        try:
            serve(job,cfg,s,watch)
        except Exception:
            print("server failed",traceback.format_exc(),flush=True)
            raise
        watch.result()
    from .verify import verify
    verify(job)

if __name__=="__main__":
    hidden()
    for tag in sys.argv[1:]:
        one(tag)
