"""Disambiguate an observed argmax with a local continuation. No training or scoring service."""
import ctypes
from collections import Counter
from pathlib import Path
import re
import shutil
import sys
from . import R,P,SRC,BASE,read,rows,sha,dump,lines,hidden,qid,desk
from .panel import get_plan,common,bind
from ..expert21 import prompt,engine

SPEC=R/"短续写约定.md"
SPEC_PIN="7177720384a540b72cc6f182989c9b24c53f92dbd95688bae9be98dc1cccb492"
M=R/"mathcheck_fit52"
C=R/"cue_fit51"
D=R/"digitcheck01"
PINS={M:"f5ed4242b64a07171808add7e7083238247b5e26839f81d62ecba15839bf8886",
      C:"413d3102d2e4bab72a93fe8586ef876b2ffdfb2fb63c063b82dcd4674ff82873",
      D:"ab1c2f8304f2323efa9a164b5b2025fc16f6c22a49bd7c9a6d64a3f0789acb2c"}
TEACH=("neutral","rule","review")
STUD=("base","ce","mix","kl")
SAMPLE=(0,26,30,105)
BUDGET=24
STOP={151643,151645}
COPY={"desk_boot.py":"boot.py","grow_gpu.py":"gpu.py","revisit_gpu.py":"revisit_gpu.py"}


def expected(local):
    return (*TEACH,*STUD) if local else ("active",*STUD)


def sources():
    assert sha(SPEC)==SPEC_PIN
    assert all(sha(d/"verified.json")==h for d,h in PINS.items())
    return dict(policy=SPEC_PIN,experiment={d.name:h for d,h in PINS.items()},
        files={f:sha(SRC/f) for f in [*COPY,"grow.py","desk.py","panel.py","cue.py"]},
        plan=sha(R/"plan.json"))


def check_prefix(person,pre,rollout,focused):
    # Accepted training paths stop at k+1. The unabridged student trajectory remains the causal source.
    assert rollout["id"]==person["id"] and rollout["i"]==person["i"]
    path=person["path"]
    all_ids=rollout["tokens"]
    assert path==rollout["kl_path"]==all_ids[:len(path)]
    assert len(pre)<len(all_ids) and pre==all_ids[:len(pre)]
    if rollout["accepted"]:
        assert len(path)==rollout["k"]+1 and person["first"]==rollout["k"]
    if len(pre)>=len(path):
        assert focused and rollout["accepted"]


def aligned_first(i,person,target,mt,ct,data,rollout):
    """Only the causal prefix plus each condition's own *predicted* ID may enter generation."""
    assert person["i"]==target["i"]==i and person["id"]==target["id"]
    assert person["active"]==target["active"] and person["path"]==target["path"]
    assert person["first"]==target["first"] and person["public"]==data["public"]
    focused=bool(person["cuts"])
    assert focused==("messages" in target)==bool(ct["conditions"])
    pre=person["cuts"]["local"] if focused else person["path"][:person["first"]]
    check_prefix(person,pre,rollout,focused)
    if focused:
        assert pre==target["prefix"]
    pub=prompt(data["public"])
    assert pub==rollout["prompt"]
    starts={}
    for a in STUD:
        v=mt[a]
        assert v["id"]==person["id"] and v["i"]==i and v["prompts"]=={"public":pub}
        assert v["first"]==len(pub)+person["first"]-1
        if focused:
            cut=v["positions"][f"{a}_public_local_{i}"]
            assert cut["index"]==len(pub)+len(pre)-1
            starts[a]=dict(prompt=pub,head=cut["top"])
        else:
            starts[a]=dict(prompt=pub,head=v["top"])
    teacher=mt["teacher"]
    assert ct["i"]==teacher["i"]==i and ct["id"]==teacher["id"]==person["id"]
    assert ct["active"]==teacher["prompts"]["active"]==prompt(target["active"])
    assert ct["top"]==teacher["top"] and ct["lp"]==teacher["first_lp"]
    if focused:
        assert set(ct["conditions"])==set(TEACH)
        for a in TEACH:
            value=ct["conditions"][a]
            msg=prompt(target["messages"][a])
            assert msg==value["msg"] and len(msg)+len(pre)-1==value["index"]
            starts[a]=dict(prompt=msg,head=value["top"])
        assert len({len(starts[a]["prompt"]) for a in TEACH})==1
    else:
        assert ct["index"]==len(ct["active"])+len(pre)-1
        starts["active"]=dict(prompt=ct["active"],head=ct["top"])
    assert set(starts)==set(expected(focused))
    assert all(0<=r["head"]<151643 and len(r["prompt"])+len(pre)+BUDGET<32768 for r in starts.values())
    assert not STOP.intersection(pre)
    return dict(i=i,id=data["id"],q=qid(data),prefix=pre,local=focused,starts=starts)


def material():
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    pins=sources()
    plan=get_plan()
    assert not plan["sealed"] and sha(P/"fit.jsonl")==plan["source"]["fit.jsonl"]
    prior=desk.verify_files(M,True)
    cue=desk.verify_files(C,True)
    assert prior["uuid"]==cue["uuid"] and cue["anchor"]==M.name
    assert prior["sha"]["boot.py"]==cue["sha"]["boot.py"]==sha(SRC/"desk_boot.py")
    assert read(C/"verified.json")["reference"]==PINS[M]
    assert read(D/"verified.json")["inputs"][C.name]==PINS[C]
    raw,sub=rows(M/"payload/inputs.jsonl"),rows(C/"payload/inputs.jsonl")
    public=rows(P/"fit.jsonl")
    actual=R/"kl_fit02"
    assert sha(actual/"returned.json")=="c1ae41bcb6944415da9e8ebd5678451cd75d0b259239fd02a5e671831700e4f7"
    assert sha(actual/"result/rollouts.jsonl")==read(actual/"returned.json")["files"]["result/rollouts.jsonl"]
    original=rows(actual/"result/rollouts.jsonl")
    assert [z["id"] for z in original]==plan["fit"]
    assert [z["i"]+1 for z in raw if len(z["cuts"].get("local",[]))>=len(z["path"])]==[31,87,119]
    archive={k:rows(M/"result"/(k+".jsonl")) for k in (*STUD,"teacher")}
    saved=rows(C/"result/scores.jsonl")
    for data in [public,raw,sub,saved,*archive.values()]:
        assert len(data)==128 and [x["id"] for x in data]==plan["fit"]
    ret=[]
    with safe_open(M/"result/positions.safetensors",framework="pt",device="cpu") as f:
        for i,(m,c,d,b) in enumerate(zip(raw,sub,public,saved,strict=True)):
            row=aligned_first(i,m,c,{k:v[i] for k,v in archive.items()},b,d,original[i])
            if row["local"]:
                def confirm(a,g):
                    assert g.shape==(152064,) and g.isfinite().all()
                    assert int(g.argmax())==row["starts"][a]["head"]
                with safe_open(C/f"result/{i}.safetensors",framework="pt",device="cpu") as y:
                    for a in TEACH:confirm(a,y.get_tensor(a))
                for a in STUD:confirm(a,f.get_tensor(f"{a}_public_local_{i}"))
            ret.append(row)
    selected=[x["i"] for x in ret if x["local"]]
    assert len(selected)==22 and all(n in selected for n in SAMPLE[1:]) and SAMPLE[0] not in selected
    assert sum(len(x["starts"]) for x in ret)==684
    assert all(m["folder"]==a+"_fit02" for a,m in prior["models"].items())
    for a,t in prior["models"].items():
        confirmed=read(R/t["folder"]/"verified.json")
        assert confirmed["fit"]==128 and confirmed["start"]==read(R/"pairedfit01/verified.json")["initial"]
        assert confirmed["student"]==t["files"]["adapter_model.safetensors"]
    return ret,dict(inputs=pins,models=prior["models"],device=prior["uuid"])


def freeze(folder):
    folder.mkdir()
    incoming,meta=material()
    lines(folder/"paths.jsonl",incoming)
    dump(folder/"verified.json",dict(**meta,rows=sha(folder/"paths.jsonl"),seed=42,
        limit=BUDGET,fit=0,forward=0,api=0,steps=0,paired=22,people=128,segments=684))
    print("locked",folder.name,len(incoming),684)


def validate_steps(seq,head,end,limit=BUDGET):
    assert seq and 1<=len(seq)<=limit and seq[0]==head and not STOP.intersection(seq[:-1])
    assert all(type(t) is int and 0<=t<152064 for t in seq)
    assert end==(seq[-1] in STOP) and (end or len(seq)==limit)


def validate_one(record,before,a):
    start=before["starts"][a]
    assert record["i"]==before["i"] and record["id"]==before["id"] and record["arm"]==a
    assert record["local"]==before["local"] and record["model"]==(a if a in STUD else "teacher")
    assert record["input"]==start["prompt"]+before["prefix"]+[start["head"]]
    assert record["first"]==len(record["input"])-2
    seq=record["tokens"]
    validate_steps(seq,start["head"],record["end"])
    assert len(record["pairs"])==len(seq)-1
    for token,(best,x,second,y) in zip(seq[1:],record["pairs"],strict=True):
        assert best==token and best!=second and 0<=second<152064 and x>=y and abs(x)<1e5 and abs(y)<1e5
    text=engine().decode(seq,skip_special_tokens=True)
    assert text==record["text"]
    return dict(i=record["i"],arm=a,id=record["id"],local=before["local"],q=before["q"],
                first=start["head"],tokens=seq,text=text,stop=record["end"],empty=not text.strip())


def inspect_records(data,records):
    pending={(x["i"],a):x for x in data for a in expected(x["local"])}
    out=[]
    for z in records:
        match=(z["i"],z["arm"])
        assert match in pending
        out.append(validate_one(z,pending.pop(match),match[1]))
    assert not pending
    return sorted(out,key=lambda x:(x["i"],x["arm"]))


def frozen(plan):
    assert re.fullmatch("growplan[0-9]+",plan)
    f=R/plan
    data,meta=material()
    v=read(f/"verified.json")
    assert all(v[k]==value for k,value in meta.items())
    assert v["rows"]==sha(f/"paths.jsonl") and data==rows(f/"paths.jsonl")
    return data,meta


def comparable(c,b):
    assert b["smoke"] and not c["smoke"]
    assert all(b["sha"][j]==v for j,v in c["sha"].items() if j!="inputs.jsonl")
    keys=set(c)-{"sha","smoke"}
    assert keys==set(b)-{"sha","smoke"} and all(b[k]==c[k] for k in keys)


def verify(job,plan,data,meta):
    cfg=desk.verify_files(job,True)
    smoke=cfg["smoke"]
    assert cfg["arm"]=="grow" and cfg["batch"]==4 and cfg["limit"]==BUDGET
    assert cfg["input_pin"]==sha(R/plan/"verified.json") and cfg["study"]==meta["inputs"]==sources()
    assert cfg["uuid"]==meta["device"] and cfg["models"]==meta["models"]
    assert all(cfg["sha"][out]==sha(SRC/name) for name,out in COPY.items())
    assert rows(job/"payload/inputs.jsonl")==data
    out=job/"result"
    done=read(out/"done.json")
    assert done["teacher"]==BASE and done["n"]==len(data)==(4 if smoke else 128)
    assert done["models"]==cfg["models"] and done["deterministic"]
    assert done["seed"]==42 and done["steps"]==done["gradients"]==0
    assert done["checked_heads"]==(3*7 if smoke else 0)
    assert done["chunk"]==128 and done["cache_steps"]>0
    assert read(job/"exit.json")["exit"]==0 and read(job/"local_launch.json")["hidden"]
    results=inspect_records(data,rows(out/"generated.jsonl"))
    assert len(results)==done["segments"]==(26 if smoke else 684)
    assert sum(z["local"] for z in results)==(21 if smoke else 154)
    if not smoke:
        test_path=R/job.name.replace("_fit","_smoke")
        pilot=read(test_path/"verified.json")
        assert pilot["technical"] and pilot["data"]==sha(test_path/"responses.jsonl")
        comparable(cfg,desk.verify_files(test_path,True))
        assert [z for z in results if z["i"] in SAMPLE]==rows(test_path/"responses.jsonl")
    lines(job/"responses.jsonl",results)
    def describe(group):
        return dict(n=len(group),empty=sum(x["empty"] for x in group),stop=sum(x["stop"] for x in group),
                    at_limit=sum(len(x["tokens"])==BUDGET for x in group))
    stats={k:describe([z for z in results if z["arm"]==k]) for k in ["active",*TEACH,*STUD]}
    dump(job/"verified.json",dict(at=desk.stamp(),study=meta["inputs"],plan=cfg["input_pin"],
        technical=smoke,bind=sha(job/"payload/bind.json"),receipt=sha(job/"returned.json"),log=sha(job/"run.log"),
        data=sha(job/"responses.jsonl"),raw=sha(out/"generated.jsonl"),limit=BUDGET,stats=stats,
        segments=len(results),paired=3 if smoke else 22,repeated=0 if smoke else 26,
        forward=len(data),fit=0,steps=0,api=0,dev=0,device=cfg["uuid"]))
    dump(job/"review.json",dict(summary=sha(job/"verified.json"),validator=sha(Path(__file__)),backend=cfg["backend"]))
    print("verified",job.name,len(data),len(results),stats)


def run(name,plan,check):
    match=re.fullmatch(r"grow_(smoke|fit)([5-9]\d)",name)
    assert match
    smoke=match[1]=="smoke"
    full,meta=frozen(plan)
    data=[full[i] for i in SAMPLE] if smoke else full
    job=R/name
    if check:
        verify(job,plan,data,meta)
        return
    gpu=desk.architecture()
    assert gpu[0]==meta["device"]
    folder=common(job)
    for a,b in COPY.items():shutil.copyfile(SRC/a,folder/b)
    lines(folder/"inputs.jsonl",data)
    c=bind(folder,arm="grow",uuid=gpu[0],card=gpu[1],smoke=smoke,backend="local-cuda",
           revision=get_plan()["revision"],base_files=desk.versions(),versions=desk.VERSIONS,
           controller=sha(Path(desk.__file__)),batch=4,policy=sha(desk.RULE),seed=42,minfree=6150,
           models=meta["models"],input_pin=sha(R/plan/"verified.json"),protocol=plan,study=meta["inputs"],
           limit=BUDGET,smoke_people=list(SAMPLE))
    assert c==desk.verify_files(job)
    if not smoke:
        test=R/("grow_smoke"+match[2])
        v=read(test/"verified.json")
        assert v["technical"] and v["forward"]==4 and v["segments"]==26 and v["steps"]==v["api"]==0
        assert sha(test/"verified.json")==read(test/"review.json")["summary"]
        assert v["data"]==sha(test/"responses.jsonl")
        assert rows(test/"payload/inputs.jsonl")==[full[i] for i in SAMPLE]
        comparable(c,desk.verify_files(test,True))
    desk.run_child(job)
    verify(job,plan,data,meta)


def exclusive(*args):
    h=ctypes.windll.kernel32
    h.CreateMutexW.restype=ctypes.c_void_p
    h.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_bool,ctypes.c_wchar_p]
    mutex=h.CreateMutexW(None,True,"Local\\OPSD_correction22_single_local_card")
    assert mutex and h.GetLastError()!=183
    try:run(*args)
    finally:
        h.ReleaseMutex(ctypes.c_void_p(mutex))
        h.CloseHandle(ctypes.c_void_p(mutex))


if __name__=="__main__":
    hidden()
    assert __debug__
    op,name,*other=sys.argv[1:]
    if op=="prepare":
        assert not other and re.fullmatch("growplan[0-9]+",name)
        freeze(R/name)
    elif op in ("run","verify"):
        assert len(other)==1
        exclusive(name,other[0],op=="verify")
    else:raise ValueError(op)
