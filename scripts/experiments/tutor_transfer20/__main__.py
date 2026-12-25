"""One immutable package per development probe. Launch via the central hidden runner."""
import argparse
import math
import re
import shutil
import sys

from . import ROOT,SRC,FB,LOSS,P,PLAN,BASE,DEV,DEV_SHA,ARM,read,rows,lines,dump,sha
from .panel import panel,describe
from .score import summarize

GROUPS={"initial":["sft"],"core":["b0","b1","b2","b3","b5"],
        "target":["b0","b4","b6","b7","b8"],
        "classroom":["b0","live","always","select","brief","mask","placebo"]}


def arm_meta(key):
    if key=="sft":
        return dict(key=key,sha=BASE,config="3a2ecd27bc4f58d4a9e71a4aaaae5e3542f91310bac7f773ac99136c5e9764f6")
    job=ARM[key]
    ok=read(job/"verified.json")
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and ok.get("passed",True) and not ok.get("smoke",False)
    assert ret["source"]=="opsd-bupt/runs/"+job.parent.name+"/"+job.name
    assert sha(job/"payload/dev.jsonl")==DEV_SHA and sha(job/"payload/code.zip")==sha(P/"code.zip")
    b=read(job/"payload/bind.json")
    assert not b["smoke"] and b["parent"]==BASE and b.get("student_sha",BASE)==BASE
    assert all(sha(job/"payload"/f)==v for f,v in b["sha"].items())
    assert all(sha(job/f)==h for f,h in ret["files"].items())
    assert len(rows(job/"result/responses.jsonl"))==140 and len(rows(job/"result/steps.jsonl"))==32
    assert all(e["updated"] and e["base_equal"] for e in rows(job/"result/steps.jsonl"))
    path=job/"result/adapter"
    assert read(path/"adapter_config.json")["r"]==8
    return dict(key=key,project=job.parent.name,stage=job.name,sha=sha(path/"adapter_model.safetensors"),
                config=sha(path/"adapter_config.json"),verified=sha(job/"verified.json"),returned=sha(job/"returned.json"))


def stage(tag):
    assert re.fullmatch("[a-z0-9_]+",tag)
    return ROOT/tag


def prepare(job,group,smoke):
    p=job/"payload"
    p.mkdir(parents=True)
    (job/"source").mkdir()
    for f in SRC.glob("*.py"):
        shutil.copyfile(f,job/"source"/f.name)
    data=panel()
    arms=[arm_meta(k) for k in GROUPS[group]]
    assert len(set(v["sha"] for v in arms))==len(arms)
    desc=describe(data)
    assert desc==dict(n=140,qids=92,facts=362,distinct_unambiguous=360,mixed=110,empty=4,swap=85,n_queries=1730)
    lines(p/"panel.jsonl",data)
    shutil.copyfile(SRC/"gpu.py",p/"gpu.py")
    shutil.copyfile(P/"code.zip",p/"code.zip")
    shutil.copyfile(DEV,p/"dev.jsonl")
    verified=FB/"probe_smoke01/payload/base_verification.json"
    assert sha(verified)==read(verified.parent/"bind.json")["sha"][verified.name]
    shutil.copyfile(verified,p/verified.name)
    fp=read(verified)
    cfg=dict(kind="probe",smoke=smoke,treatment=group,arms=arms,parent=BASE,plan=sha(PLAN),
             revision=fp["base_revision"],seed=42,steps=0,api=0,seal=False,all=desc,
             source={f.name:sha(f) for f in (job/"source").glob("*.py")},
             sha={f.name:sha(f) for f in p.iterdir()})
    if not smoke:
        pilots=[]
        for v in ROOT.glob(group+"_smoke*/verified.json"):
            receipt=read(v)
            bind=v.parent/"payload/bind.json"
            previous=read(bind)
            # Bind actual runtime, input bytes, arm list and local scoring. An adjacent
            # reporting script added later is not sent to the GPU.
            if receipt["passed"] and receipt["smoke"] and sha(bind)==receipt["bind"]:
                match=all(previous["source"][f]==cfg["source"][f] for f in ("gpu.py","panel.py","score.py"))
                same=previous==dict(cfg,smoke=True,source=previous["source"])
                if match and same:
                    pilots.append(v.parent.name)
        assert pilots, "Need an identical technical run first"
        cfg["pilot"]=sorted(pilots)[-1]
    dump(p/"bind.json",cfg)
    dump(job/"prepared.json",dict(bind=sha(p/"bind.json"),arms=list(GROUPS[group]),n=4 if smoke else 140))
    print("prepared",job.name,group,smoke,desc)


def check_initial(job,n):
    from ..tutor_readout20.audit import verify as check, TOK, GOLD, measure
    from ..tutor_harness20.design import tokenizer
    dev=rows(DEV)[:n]
    texts=rows(job/"result/responses.jsonl")
    assert len(texts)==n
    for x,y in zip(texts,dev,strict=True):
        check(x,y,tokenizer())
    gold={x["_key"]:x["diagnosis"] for x in rows(GOLD)}
    diag=measure([gold[x["id"]] for x in texts],[x["prediction"] for x in texts])
    audit=dict(diagnosis_fixed_offline=diag,n=n,sha=sha(job/"result/responses.jsonl"),student=BASE,steps=0,api=0,
               cap=sum(len(x["tokens"])==192 for x in texts),empty=sum(not x["content"].strip() for x in texts),
               tokenizer=sha(TOK),batch=12,limit=192,greedy=True)
    dump(job/"audit.json",audit)
    return audit


def verify(job):
    b=read(job/"payload/bind.json")
    sign=sha(job/"payload/bind.json")
    assert sign==read(job/"prepared.json")["bind"] and b["plan"]==sha(PLAN)
    assert all(sha(job/"payload"/f)==v for f,v in b["sha"].items())
    assert b["arms"]==[arm_meta(k) for k in GROUPS[b["treatment"]]]
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and sha(job/"return.tar")==ret["archive"]
    assert all(sha(job/f)==v for f,v in ret["files"].items())
    done=read(job/"result/done.json")
    assert done["parameters_unchanged"] and done["steps"]==done["api"]==0
    data=panel()
    assert rows(job/"payload/panel.jsonl")==data
    if b["smoke"]:
        data=data[:4]
    pilot=None
    if not b["smoke"]:
        pilot=ROOT/b["pilot"]
        assert read(pilot/"verified.json")["passed"]
    audits={}
    samples=[]
    for v,c in zip(b["arms"],done["arms"],strict=True):
        k=v["key"]
        assert k==c["key"] and v["sha"]==c["adapter"] and len(data)==c["n"]
        path=job/"result"/(k+".jsonl")
        assert sha(path)==c["file"]
        measured=rows(path)
        if pilot:
            assert measured[:4]==rows(pilot/"result"/path.name)
        assert measured[0]["checked"] and measured[0]["single_max_relative_difference"]<.055
        assert not any(y["checked"] for y in measured[1:])
        outcome,records=summarize(data,measured,k)
        audits[k]=outcome
        samples.extend(records)
    if b["treatment"]=="initial":
        check_initial(job,len(data))
    dump(job/"metrics.json",audits)
    lines(job/"people.jsonl",samples)
    receipt=dict(passed=True,smoke=b["smoke"],kind="probe",treatment=b["treatment"],bind=sign,
                 steps=0,api=0,model=[v["sha"] for v in b["arms"]],version=sha(SRC/"score.py"),
                 summary=sha(job/"metrics.json"),records=sha(job/"people.jsonl"),**describe(data))
    dump(job/"verified.json",receipt)
    print("verified",job.name,receipt)


def main():
    cmd,tag,*args=sys.argv[1:]
    job=stage(tag)
    if cmd=="prepare":
        parser=argparse.ArgumentParser()
        parser.add_argument("stage",choices=["probe"])
        parser.add_argument("size",choices=["smoke","full"])
        parser.add_argument("--arm",choices=tuple(GROUPS),required=True)
        opts=parser.parse_args(args)
        prepare(job,opts.arm,opts.size=="smoke")
    elif cmd=="verify":
        assert not args
        verify(job)
    else:
        raise ValueError(cmd)

if __name__=="__main__":
    main()
