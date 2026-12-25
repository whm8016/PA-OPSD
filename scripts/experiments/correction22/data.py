"""Read only inputs pinned before the first live review; do not send a key or local client to GPU."""
import shutil,re
from . import R,P,BASE,SRC,ARMS,UUID,DK,sha,read,rows,dump,lines
from .panel import get_plan,bind,common,NOTE

def make_fit():
    fit=rows(P/"fit.jsonl")
    ds=rows(DK/"demo.jsonl")
    for i,(x,y) in enumerate(zip(fit,ds,strict=True)):
        assert all(x[k]==y[k] for k in ("id","prediction","public"))
        assert x["teacher"][-1]["content"].startswith(x["public"][-1]["content"])
        assert NOTE not in x["public"][-1]["content"] and "<|" not in y["content"]
        x.update(i=i,content=y["content"],note=NOTE)
    assert sum(x["content"]!=y["content"] for x,y in zip(fit,rows(P/"fit.jsonl")))==115
    return fit

def package(job,key,smoke):
    p=common(job)
    data=make_fit()
    assert [x["id"] for x in data]==get_plan()["fit"]
    assert [x["id"] for x in rows(P/"dev.jsonl")]==get_plan()["dev"]
    for f in ("gpu.py","dev.jsonl"):shutil.copyfile(P/f,p/f)
    for f in ("loss.py","learn.py"):shutil.copyfile(SRC/f,p/f)
    lines(p/"fit.jsonl",data)
    client={f:sha(SRC/f) for f in ["panel.py","edit.py","broker.py","approval.py","data.py"]}
    cfg=bind(p,arm="joint",key=key,smoke=smoke,weights=list(ARMS[key]),uuid=UUID,client=client)
    return cfg

def verify_probe():
    folder=R/"probe_fit01"
    verified=read(folder/"verified.json")
    assert verified["steps"]==0 and verified["forward"]==128 and verified["parent"]==BASE
    assert verified["pairs"]==sha(folder/"pairs.jsonl") and verified["forward_logits"]==168 and verified["max_error"]<1e-4
    assert all(sha(folder/f)==h for f,h in read(folder/"returned.json")["files"].items())
    return verified

def check_job(job,verify_pilot=True):
    m=re.fullmatch(r"(ce|kl|mix)_(smoke|fit)(\d+)",job.name)
    assert job.parent==R and m
    key,mode,num=m.groups()
    smoke=mode=="smoke"
    get_plan()
    verify_probe()
    cfg=package(job,key,smoke) if not job.exists() else read(job/"payload/bind.json")
    assert cfg["key"]==key and cfg["smoke"]==smoke and cfg["weights"]==list(ARMS[key])
    assert cfg["uuid"]==UUID and cfg["plan"]==sha(R/"plan.json")
    assert all(sha(job/"payload"/f)==h for f,h in cfg["sha"].items())
    assert all(sha(SRC/f)==h for f,h in cfg["client"].items())
    assert all(sha(SRC/f)==cfg["sha"][f] for f in ("learn.py","loss.py"))
    if not smoke and verify_pilot:
        here=R/(key+"_smoke"+num)
        assert read(here/"payload/bind.json")==dict(cfg,smoke=True)
        v=read(here/"verified.json")
        assert v["fit"]==4 and v["steps"]==1 and 0<v["accepted"]<4 and v["key"]==key
        assert v["min_change"]>0 and v["min_gradient"]>0 and v["reloaded"] and v["unmodified_teacher"]==BASE
        assert all(sha(here/f)==h for f,h in read(here/"returned.json")["files"].items())
    return cfg
