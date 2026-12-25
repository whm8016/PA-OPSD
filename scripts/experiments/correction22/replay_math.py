"""Short-batch and full verification of two candidate positions on the same KL training trajectory."""
import math,re,shutil,sys
from . import R,ARMS,P,BASE,SRC,UUID,read,rows,lines,dump,sha,hidden
from .panel import common,bind,get_plan
from .launch import run
from .live_math import SPEC,SOURCE,PAIR,collect
from .revisit import cases
from .compare import summary,bootstrap
from ..expert21 import prompt

def spec():
    return dict(policy=sha(SOURCE/"verified.json"),actual=sha(SOURCE/"result/rollouts.jsonl"),
        protocol=sha(SPEC),code={m:sha(SRC/(m+".py")) for m in ("live_math","replay_math","live_math_gpu","revisit_gpu")},
        plan=sha(R/"plan.json"))

def freeze(tag):
    root=R/tag
    root.mkdir()
    a,b=collect()
    lines(root/"table.jsonl",a)
    lines(root/"inputs.jsonl",b)
    dump(root/"verified.json",dict(spec=spec(),n=len(a),math=sum(x["math"] for x in a),
        selected=len(PAIR),table=sha(root/"table.jsonl"),inputs=sha(root/"inputs.jsonl"),steps=0,api=0))
    print(tag,len(a),len(PAIR))

def check_source(tag,m):
    # Preserve the initial source manifest and its archived code. Only the new audited
    # implementation can be used, with byte-identical rederived inputs and comparisons.
    expected=spec()
    if tag=="live01":
        assert sha(R/"live01/verified.json")=="a874d3088b1f7067d28fd4701a9581ded0bca4cc20aae125115fd2972383024a"
        assert read(R/"live02/verified.json")==dict(m,spec=expected)
        assert sha(R/"live02/table.jsonl")==m["table"] and sha(R/"live02/inputs.jsonl")==m["inputs"]
        for module in ("live_math_gpu","replay_math"):
            expected["code"][module]=sha(R/"auditfix01"/(module+".py"))
    assert m["spec"]==expected

def anchor(tag):
    root=R/tag
    m=read(root/"verified.json")
    check_source(tag,m)
    assert m["n"]==128 and m["selected"]==len(PAIR)
    assert sha(root/"table.jsonl")==m["table"] and sha(root/"inputs.jsonl")==m["inputs"]
    table,work=rows(root/"table.jsonl"),rows(root/"inputs.jsonl")
    assert [t["id"] for t in table]==[t["id"] for t in work]==get_plan()["fit"]
    assert all((i,t["id"])==(t["i"],u["id"]) for i,(t,u) in enumerate(zip(table,work,strict=True)))
    assert {t["i"] for t in table if t.get("data")}==set(PAIR)
    return table,work

def package(folder,source,labels):
    assert re.fullmatch("mathcheck_(smoke|fit)[0-9]+",folder.name)
    sm="_smoke" in folder.name
    table,work=anchor(source)
    _,models=cases(labels,sm)
    if sm:table,work=table[:4],work[:4]
    if not folder.exists():
        p=common(folder)
        (p/"boot.py").write_bytes((P/"gpu.py").read_text("utf8").split("@torch.inference_mode()")[0].encode())
        shutil.copyfile(SRC/"revisit_gpu.py",p/"revisit_gpu.py")
        shutil.copyfile(SRC/"live_math_gpu.py",p/"gpu.py")
        lines(p/"inputs.jsonl",work)
        bind(p,arm="math_replay",models=models,source=source,smoke=sm,uuid=UUID,
            pinned=sha(R/source/"verified.json"))
    p=folder/"payload"
    cfg=read(p/"bind.json")
    assert cfg["parent"]==BASE and cfg["models"]==models and cfg["smoke"]==sm and cfg["uuid"]==UUID
    assert cfg["source"]==source and cfg["pinned"]==sha(R/source/"verified.json")
    assert all(sha(p/f)==h for f,h in cfg["sha"].items()) and rows(p/"inputs.jsonl")==work
    assert sha(p/"gpu.py")==sha(SRC/"live_math_gpu.py") and sha(p/"revisit_gpu.py")==sha(SRC/"revisit_gpu.py")
    if not sm:
        pilot=folder.parent/folder.name.replace("_fit","_smoke")
        signs=read(pilot/"verified.json")
        pc=read(pilot/"payload/bind.json")
        assert signs["technical"] and signs["forward"]==4 and signs["pairs"]>0
        assert pc["uuid"]==UUID and pc["pinned"]==cfg["pinned"] and pc["smoke"]
        assert all(cfg["sha"][k]==pc["sha"][k] for k in cfg["sha"] if k!="inputs.jsonl")
        assert all(sha(pilot/f)==h for f,h in read(pilot/"returned.json")["files"].items())
        assert rows(pilot/"payload/inputs.jsonl")==work[:4]
    return cfg,table,work

def support(y,g):
    lo,hi=y["old"],y["new"]
    assert hi!=lo and g.shape==(152064,) and g.isfinite().all()
    h=g.double()
    prob=h.softmax(-1)
    return dict(margin=float(h[hi]-h[lo]),new=float(prob[hi]),old=float(prob[lo]),top=int(h.argmax()))

def aggregate(events):
    out={}
    for which in ("splice","local"):
        data=[x for x in events if x["which"]==which]
        def stat(group):
            def effect(a,b):
                vv=[x["score"][a]["margin"]-x["score"][b]["margin"] for x in group]
                return dict(**summary(vv),weighted=sum(vv)/128,ci=bootstrap(vv,[x["q"] for x in group]) if vv else None,
                    to_new=sum(x["score"][a]["margin"]>0>=x["score"][b]["margin"] for x in group),
                    to_old=sum(x["score"][a]["margin"]<=0<x["score"][b]["margin"] for x in group))
            return dict(n=len(group),questions=len({x["q"] for x in group}),covered=sum(x["covered"] for x in group),
                  approved=sum(x["approved"] for x in group),reason_used=sum(x["trained_with_reason"] for x in group),
                  n_same=sum(x["same"] for x in group),fragment=sum(x["fragment"] for x in group),
                  prefer={k:sum(x["score"][k]["margin"]>0 for x in group) for k in ("teacher","feedback","generic","base",*ARMS)},
                  vs_plain=effect("feedback","teacher"),vs_generic=effect("feedback","generic"),
                  student={a:effect(a,"base") for a in ARMS})
        out[which]=dict(all=stat(data),no_literal=stat([x for x in data if not x["literal"] and not x["fragment"]]),
             different=stat([x for x in data if not x["same"]]),text=stat([x for x in data if not x["image"]]),
             rejected=stat([x for x in data if not x["approved"]]))
    a,b=([x for x in events if x["which"]==k] for k in ("local","splice"))
    assert all(x["i"]==y["i"] for x,y in zip(a,b,strict=True))
    def gain(v):return v["score"]["feedback"]["margin"]-v["score"]["generic"]["margin"]
    diff=[gain(x)-gain(y) for x,y in zip(a,b)]
    out["excess"]=dict(**summary(diff),ci=bootstrap(diff,[x["q"] for x in a]))
    return out

def verify(folder,cfg,table,work):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    d=folder/"result"
    done=read(d/"done.json")
    assert all(sha(folder/k)==v for k,v in read(folder/"returned.json")["files"].items())
    assert done["n"]==len(work) and done["gradients"]==done["steps"]==0 and done["teacher"]==BASE
    assert done["deterministic"] and done["models"]==cfg["models"]
    outputs={k:rows(d/(k+".jsonl")) for k in ("base","teacher",*ARMS)}
    assert all(len(r)==len(work) for r in outputs.values())
    raw=rows(SOURCE/"result/rollouts.jsonl")[:len(work)]
    seen=set();obs=[];overlap=[];delta=[]
    with safe_open(d/"positions.safetensors",framework="pt",device="cpu") as f:
        for i,(x,t,u) in enumerate(zip(work,table,raw,strict=True)):
            assert x["id"]==t["id"]==u["id"] and x["i"]==t["i"]==u["i"]==i
            assert x["path"]==u["kl_path"] and u["k"]==x["first"] and u["kl"]["count"]==t["count"]
            assert u["teacher"]==prompt(x["active"]) and u["prompt"]==prompt(x["public"])
            for arm,arr in outputs.items():
                r=arr[i]
                fields=["active","teacher"]+(["generic","feedback"] if x["cuts"] else []) if arm=="teacher" else ["public"]
                assert r["id"]==u["id"] and r["i"]==i and r["prompts"]=={a:prompt(x[a]) for a in fields}
                assert math.isfinite(r["first_lp"]) and r["first_lp"]<=0
                assert r["first"]==u["teacher_index" if arm=="teacher" else "student_index"]
                if arm=="teacher" and t["approved"]:
                    err=abs(u["teacher_feedback"][1]-r["first_lp"])
                    delta.append(err)
                    assert err<5e-5,(i,err)
                if not x["cuts"]:assert not r["positions"]
            if not x["cuts"]:continue
            for which,m in t["data"].items():
                assert x["cuts"][which]==u["tokens"][:m["k"]] and u["tokens"][m["k"]]==m["old"]
                result={}
                for arm,arr in outputs.items():
                    r=arr[i]
                    for field,p in r["prompts"].items():
                        key=f"{arm}_{field}_{which}_{i}"
                        if field=="active" and not m["covered"]:
                            assert key not in r["positions"]
                            continue
                        assert key not in seen
                        seen.add(key)
                        pos=r["positions"][key]
                        assert pos["index"]==len(p)+m["k"]-1
                        s=support(m,f.get_tensor(key))
                        assert s["top"]==pos["top"]
                        result[arm if field=="public" else field]=s
                if m["covered"]:
                    ref="feedback" if t["approved"] else "teacher"
                    assert x["active"]==x[ref]
                    overlap.append(abs(result[ref]["margin"]-result["active"]["margin"]))
                obs.append(dict(i=i,q=t["q"],which=which,score=result,approved=t["approved"],
                     same=t["same"],image=t["image"],category=t["category"],**m))
    assert len(obs)==2*sum(t.get("data") is not None for t in table)
    with safe_open(d/"positions.safetensors",framework="pt",device="cpu") as f:assert set(f.keys())==seen
    assert len(seen)==done["records"] and len(delta)==sum(t["approved"] for t in table)
    lines(folder/"measured.jsonl",obs)
    v=dict(technical=cfg["smoke"],spec=spec(),api=0,steps=0,fit=0,forward=len(work),dev=0,
       records=len(seen),eligible=sum(t["math"] for t in table),pairs=len(obs)//2,positions=sum(t["count"] for t in table),
       max_score_error=max(delta),matched_prior=len(delta),max_active_gap=max(overlap),
       seconds=done["seconds"],row=sha(folder/"measured.jsonl"),logits=sha(d/"positions.safetensors"),
       stats=aggregate(obs) if not cfg["smoke"] else {})
    dump(folder/"verified.json",v)
    print(folder.name,v["forward"],v["pairs"],v["max_active_gap"],v["max_score_error"])

if __name__=="__main__":
    hidden()
    op,tag,*args=sys.argv[1:]
    assert tag.isalnum()
    if op=="freeze":freeze(tag)
    else:
        assert op in ("run","verify")
        job=R/args[0]
        args_for_verification=package(job,tag,args[1:])
        if op=="run":run(job,4500)
        verify(job,*args_for_verification)
