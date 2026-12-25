"""Package and validate a read-only short-sentence check, separate from training."""
import argparse
import sys, re, shutil
from pathlib import Path
from . import ARMS, ROOT,SRC,CORE,PLAN,FB,BASE,P,sha,read,dump,lines,rows
from .panel import roster
from .score import unpack,summarize
from ..tutor_transfer20.__main__ import arm_meta
from ..tutor_evolve20.__main__ import check_payload
from ..dk_teacher128.compare import bootstrap

def inputs():
    return {f.name:sha(f) for f in SRC.glob("*.py")}

def prepare(job,smoke):
    payload=job/"payload"
    payload.mkdir(parents=True)
    (job/"source").mkdir()
    for name in inputs():
        shutil.copyfile(SRC/name,job/"source"/name)
    letters=roster()
    lines(payload/"panel.jsonl",letters)
    for f,fn in [(SRC/"gpu.py","gpu.py"),(CORE/"gpu.py","core.py"),(P/"code.zip","code.zip")]:
        shutil.copyfile(f,payload/fn)
    first=FB/"probe_smoke01/payload/base_verification.json"
    assert sha(first)==read(first.parent/"bind.json")["sha"][first.name]
    shutil.copyfile(first,payload/first.name)
    meta=dict(kind="probe",smoke=smoke,revision=read(first)["base_revision"],parent=BASE,seed=42,steps=0,api=0,
              plan=sha(PLAN),arms=[arm_meta(k) for k in ARMS],source=inputs(),
              sha={f.name:sha(f) for f in payload.iterdir()})
    if not smoke:
        pilots=[]
        for f in sorted(ROOT.glob("word_smoke*/verified.json")):
            cfg=read(f.parent/"payload/bind.json")
            if cfg!={**meta,"smoke":True}:continue
            ok=read(f)
            assert ok["passed"] and ok["smoke"] and ok["bind"]==sha(f.parent/"payload/bind.json")
            pilots.append(dict(name=f.parent.name,receipt=sha(f)))
        assert pilots
        meta["pilot"]=pilots[-1]
    dump(payload/"bind.json",meta)
    dump(job/"prepared.json",dict(bind=sha(payload/"bind.json"),n=4 if smoke else 85,teacher=False))
    print("word",job.name,sha(payload/"bind.json"),flush=True)

def verify(job):
    p=job/"payload"
    cfg=read(p/"bind.json")
    smoke=cfg["smoke"]
    assert sha(p/"bind.json")==read(job/"prepared.json")["bind"]
    assert cfg["source"]==inputs() and cfg["plan"]==sha(PLAN)
    assert all(sha(job/"source"/n)==h for n,h in cfg["source"].items())
    assert cfg["arms"]==[arm_meta(k) for k in ARMS] and cfg["parent"]==BASE
    assert cfg["sha"]["core.py"]==sha(CORE/"gpu.py") and cfg["sha"]["gpu.py"]==sha(SRC/"gpu.py")
    check_payload(job,cfg)
    items=roster()
    assert items==rows(p/"panel.jsonl")
    if smoke:items=items[:4]
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and ret["archive"]==sha(job/"return.tar")
    assert all(sha(job/f)==h for f,h in ret["files"].items())
    d=job/"result"
    result=read(d/"done.json")
    assert set(q.name for q in d.iterdir())=={k+".jsonl" for k in ARMS}|{"done.json"}
    assert all("result/"+q.name in ret["files"] for q in d.iterdir())
    assert result["unchanged"] and result["steps"]==result["api"]==0 and result["seed"]==42
    assert result["files"]==9 and result["parent"]==BASE and result["base"]==cfg["revision"]
    assert sha(p/"bind.json")==result["bind"]
    if not smoke:
        pilot=ROOT/cfg["pilot"]["name"]
        assert sha(pilot/"verified.json")==cfg["pilot"]["receipt"]
        assert read(pilot/"payload/bind.json")=={**{k:v for k,v in cfg.items() if k!="pilot"},"smoke":True}
    summary={}
    by={}
    for v,st in zip(cfg["arms"],result["arms"],strict=True):
        key=v["key"]
        f=d/(key+".jsonl")
        assert st==dict(key=key,n=len(items),sha=sha(f),adapter=v["sha"])
        raw=rows(f)
        if not smoke:
            assert raw[:4]==rows(pilot/"result"/f.name)
        q=[unpack(x,r,i) for i,(x,r) in enumerate(zip(items,raw,strict=True))]
        summary[key]=summarize(q,smoke)
        by[key]=q
        lines(job/(key+"_computed.jsonl"),q)
    cmp={}
    if not smoke:
        for a,b in [("b0","sft"),("b1","b0")]:
            for style in ("verb","noun","field"):
                keys=[x["qid"] for x in items]
                delta=[x["by"][style]["strict"]-y["by"][style]["strict"] for x,y in zip(by[a],by[b],strict=True)]
                cmp[a+"-"+b+"-"+style]=dict(change=sum(delta),added=delta.count(1),removed=delta.count(-1),
                                            ci=bootstrap(delta,keys))
    dump(job/"summary.json",dict(groups=summary,comparisons=cmp))
    dump(job/"verified.json",dict(bind=result["bind"],passed=True,smoke=smoke,steps=0,api=0,n=len(items),
         files={f.name:sha(f) for f in [job/"summary.json",*job.glob("*_computed.jsonl")]},returned=sha(job/"returned.json")))
    print(job.name,len(items),list(summary))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("cmd",choices=["prepare","verify"])
    cli.add_argument("tag")
    cli.add_argument("args",nargs="*")
    opts=cli.parse_args()
    assert __debug__ and re.fullmatch("word(_smoke)?[0-9]+",opts.tag)
    path=ROOT/opts.tag
    if opts.cmd=="prepare":
        assert opts.args in [["probe","smoke"],["probe","full"]] and not path.exists()
        assert ("smoke" in opts.tag)==(opts.args[1]=="smoke")
        prepare(path,opts.args[1]=="smoke")
    else:
        assert not opts.args and not (path/"verified.json").exists()
        verify(path)
if __name__=="__main__":main()
