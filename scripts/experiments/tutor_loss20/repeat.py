"""Sampling-only seed check for the predeclared position-weight comparison."""
import math
import shutil
import re
import sys
from . import R, P, SRC, BASE, MODES, read, sha, rows, dump
from .panel import dry
from .verify import authorize
from ..dk_teacher128.checks import check_train
from ..first8_audit.run import factor

PLAN=R/"第二种子核对.md"
BOOK={"r0":"b0","r1":"b1"}
SEED=314

def edited(name):
    base=R/"b0_fit01/payload"/name
    assert sha(base)==read(base.parent/"bind.json")["sha"][name]
    changes={
        "gpu.py":("    seed=42,","    seed=314,\n    init_seed=42,\n    sampling_seed=314,"),
        "original.py":("torch.manual_seed(42 + i)","torch.manual_seed(314 + i)"),
        "learn.py":("seed=42+4*(number-1)","seed=torch.initial_seed()"),
    }
    code=base.read_text("utf-8")
    a,b=changes[name]
    assert code.count(a)==1
    # initialization code and fixed adapter construction deliberately stay at seed 42.
    if name=="gpu.py":
        assert "torch.manual_seed(42)" in code
    output=code.replace(a,b)
    compile(output,name,"exec")
    return output


def package(job,k,smoke):
    dry()
    base=BOOK[k]
    authorize(base)
    p=job/"payload"
    p.mkdir(parents=True)
    for name in ("dev.jsonl","fit.jsonl","code.zip"):
        shutil.copyfile(P/name,p/name)
    for name in ("gpu.py","original.py","learn.py"):
        (p/name).write_text(edited(name),encoding="utf8",newline="\n")
    cfg=dict(arm="joint",method=MODES[base],key=k,parent=BASE,seed=SEED,init_seed=42,smoke=smoke,
             source=sha(R/"b0_fit01/verified.json"),plan=sha(R/"plan.json"),protocol=sha(PLAN),
             sha={f.name:sha(f) for f in p.iterdir()})
    if not smoke:
        proof=read(R/"repeat_smokes.json")
        assert proof["passed"] and proof["seed"]==SEED
        for key,path in proof["receipts"].items():
            other=R/path["tag"]
            assert sha(other/"verified.json")==path["sha"]
            b=read(other/"payload/bind.json")
            assert b["sha"]==cfg["sha"] and b["key"]==key and b["smoke"]
        cfg["smokes"]=sha(R/"repeat_smokes.json")
    dump(p/"bind.json",cfg)


def validate(job):
    p=job/"payload"
    cfg=read(p/"bind.json")
    k=cfg["key"]
    assert cfg["method"]==MODES[BOOK[k]] and cfg["parent"]==BASE
    assert cfg["source"]==sha(R/"b0_fit01/verified.json")
    assert cfg["seed"]==SEED and cfg["init_seed"]==42
    assert cfg["plan"]==sha(R/"plan.json") and cfg["protocol"]==sha(PLAN)
    assert all(sha(p/name)==h for name,h in cfg["sha"].items())
    for name in ("gpu.py","original.py","learn.py"):
        assert (p/name).read_text("utf8")==edited(name)
    assert all(sha(p/name)==sha(P/name) for name in ("fit.jsonl","dev.jsonl","code.zip"))
    if not cfg["smoke"]:
        assert cfg["smokes"]==sha(R/"repeat_smokes.json")
    return cfg


def verify(job):
    cfg=validate(job)
    k=cfg["key"]
    smoke=cfg["smoke"]
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and sha(job/"return.tar")==ret["archive"]
    assert all(sha(job/k)==h for k,h in ret["files"].items())
    check_train(job,"joint",smoke)
    z=job/"result"
    done=read(z/"done.json")
    stats=rows(z/"supervision.jsonl")
    roll=rows(z/"rollouts.jsonl")
    steps=rows(z/"steps.jsonl")
    assert len(stats)==len(steps)==(1 if smoke else 32) and len(roll)==4*len(stats)
    assert done["teacher"]==BASE and done["seed"]==done["sampling_seed"]==SEED and done["init_seed"]==42
    for i,(s,t) in enumerate(zip(stats,steps,strict=True)):
        assert s["deterministic"] and s["method"]==cfg["method"] and s["seed"]==SEED+i*4
        assert s["number"]==s["step"]==t["batch"]==i+1 and s["batch"]==4
        assert s["teacher_gradients"]==0 and s["student_tensors"]==392 and s["student_change"]>0
        assert s["lr"]==5e-5 and s["kd_norm"]>0 and s["ce_norm"]>0
        assert math.isclose(s["joint_norm"],t["grad"],rel_tol=1e-4)
    assert len(stats[0]["checks"])==4 and max(stats[0]["checks"])<.012
    ref=rows(R/"b0_fit01/result/rollouts.jsonl")[:len(roll)]
    for i,(x,y) in enumerate(zip(roll,ref,strict=True)):
        assert all(x[a]==y[a] for a in ("id","prompt","teacher","gold","keep","weight"))
        if i<4:
            assert math.isclose(x["ce"],y["ce"],rel_tol=1e-5)
            assert x["ce_gradient"]==y["ce_gradient"]
    assert any(x["tokens"]!=y["tokens"] for x,y in zip(roll[:4],ref[:4],strict=True))
    if not smoke:
        pilot=R/read(R/"repeat_smokes.json")["receipts"][k]["tag"]
        assert rows(pilot/"result/rollouts.jsonl")==roll[:4]
        assert rows(pilot/"result/supervision.jsonl")==stats[:1]
        assert rows(pilot/"result/steps.jsonl")==steps[:1]
    s=read(job/"audit.json")
    ok=dict(passed=True,key=k,method=cfg["method"],seed=SEED,setup=42,teacher=BASE,student=s["student"],
            steps=len(steps),n=4 if smoke else 140,smoke=smoke,deterministic=True,api=0,
            sha=sha(z/"responses.jsonl"),first_error=max(stats[0]["checks"]),
            effective_l2=math.sqrt(sum(v["frobenius"]**2 for v in done["norms"].values())),
            mean_ce=sum(t["ce_norm"] for t in stats)/len(steps),mean_kd=sum(t["kd_norm"] for t in stats)/len(steps),
            mean_cosine=sum(t["cosine"] for t in stats)/len(steps))
    if not (job/"verified.json").exists():
        dump(job/"verified.json",ok)
    assert ok==read(job/"verified.json")
    print("verified",job.name,ok,flush=True)


def pair(first,second):
    runs=[R/first,R/second]
    hashes={}
    for i,job in enumerate(runs):
        ok=read(job/"verified.json")
        assert ok["key"]=="r"+str(i) and ok["smoke"] and ok["passed"] and ok["seed"]==SEED
        hashes[ok["key"]]=dict(tag=job.name,sha=sha(job/"verified.json"))
    a,b=[rows(job/"result/rollouts.jsonl") for job in runs]
    err=[]
    for x,y in zip(a,b,strict=True):
        assert all(x[k]==y[k] for k in ("id","tokens","prompt","teacher","gold","keep","weight","ce","ce_gradient"))
        n=len(x["tokens"])
        t=[(u*factor(i,n),v) for i,(u,v) in enumerate(zip(x["kl_gradient"],y["kl_gradient"],strict=True))]
        rel=math.sqrt(sum((u-v)**2 for u,v in t)/sum(v*v for u,v in t))
        assert rel<.012
        err.append(rel)
    assert len(err)==4
    res=dict(receipts=hashes,seed=SEED,matched_ce=True,matched_rollouts=True,gradient_error=err,passed=True)
    if not (R/"repeat_smokes.json").exists():
        dump(R/"repeat_smokes.json",res)
    assert read(R/"repeat_smokes.json")==res
    print("pair",res,flush=True)


def run(tag):
    from .batch import run_job
    if tag=="repeat_pair":
        return pair("r0_smoke01","r1_smoke01")
    key,mode,_=re.fullmatch(r"(r[01])_(fit|smoke)(\d+)",tag).groups()
    job=R/tag
    if not job.exists():
        package(job,key,mode=="smoke")
    cfg=validate(job)
    assert cfg["key"]==key and cfg["smoke"]==(mode=="smoke")
    run_job(R,tag)
    verify(job)

if __name__=="__main__":
    task,*args=sys.argv[1:]
    if task=="pair":
        pair(*args)
    elif task=="prepare":
        for tag in args:
            k,stage,_=re.fullmatch(r"(r[01])_(smoke)(\d+)",tag).groups()
            package(R/tag,k,True)
            print("prepared",tag,validate(R/tag)["sha"])
    else:raise ValueError(task)
