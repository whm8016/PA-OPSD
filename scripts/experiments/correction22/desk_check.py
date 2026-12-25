"""Same-device versions of three frozen checks. Keep the original 4090 D validators unchanged.
The laptop reuses its own old probe as a numeric anchor and reports the machine gap separately.
Every active first logit also has to agree with the independently loaded SFT copy on this host.
"""
import math,statistics
from . import R,BASE,SRC,ARMS,read,rows,sha,dump,lines
from .revisit import cases,ALL,PROTOCOL
from .replay_math import spec,anchor,support,aggregate
from .live_math import SOURCE
from ..expert21 import prompt


def same_machine(other,c):
    from .desk import verify_files
    prev=verify_files(other,True)
    for name in ("uuid","backend","card","versions","base_files","parent","revision","controller","seed"):
        assert prev[name]==c[name]
    assert prev["sha"]["boot.py"]==c["sha"]["boot.py"]
    assert prev["sha"]["code.zip"]==c["sha"]["code.zip"]
    assert sha(other/"verified.json")==read(other/"review.json")["summary"]
    assert read(other/"verified.json")["forward"]==128
    return other


def local_probe(c):
    origin=R/"probe_fit51"
    return same_machine(origin,c)


def verify(job,route,c,items):
    if route=="relation":
        from .localmath import locked
        _,table=locked(c["source"])
        check_relation(job,c["source"],items["probe"],table)
    elif route=="revisit":
        same_machine(R/c["more"],c)
        check_revisit(job)
    elif route=="mathcheck":
        table,work=anchor(c["source"])
        assert work[:len(items["inputs"])]==items["inputs"]
        check_live(job,c,table[:len(items["inputs"])],items["inputs"])
    else:raise ValueError(route)


def prior_gap(raw,second):
    assert second["i"]==raw["i"] and second["first"]==raw["first"] and second["top"]==raw["top"]
    assert second["lp"]==raw["first_lp"] and math.isfinite(raw["first_lp"])
    return second["lp"]


def check_relation(job,source,tasks,table):
    from safetensors import safe_open
    import torch
    from .localmath import effects as relation_effects
    torch.set_num_threads(1)
    cfg=read(job/"payload/bind.json")
    res=job/"result"
    done=read(res/"done.json")
    assert (done["n"],done["teacher"],done["steps"],done["gradients"])==(len(tasks),BASE,0,0)
    assert done["deterministic"] and done["vocab"]==152064
    pairs=[];seen=set()
    ref=rows(local_probe(cfg)/"result/probabilities.jsonl")
    assert len(ref)==128
    with safe_open(res/"decisions.safetensors",framework="pt",device="cpu") as f:
        for x,y in zip(tasks,rows(res/"probabilities.jsonl"),strict=True):
            i=x["i"]
            assert (i,x["id"])==(y["i"],y["id"])
            assert y["prompts"]=={k:prompt(x[k]) for k in ("public","teacher","generic","feedback") if k in x}
            assert all(y["prompts"][k]==ref[i]["prompts"][k] for k in ("public","teacher"))
            assert abs(ref[i]["anchor_kl"]-y["anchor_kl"])<1e-5 and y["anchor_kl"]>=-1e-5
            for a,b in zip(x["eligible"],y["positions"],strict=True):
                k=a["k"];new,old=a["a"][0],a["b"][0]
                assert (k,new,old,"relation")==(b["k"],b["a"],b["b"],b["name"]) and x["old"][k]==old!=new
                assert len(y["prompts"]["generic"])==len(y["prompts"]["feedback"])
                v=dict(i=i,q=x["question"],k=k,a=new,b=old)
                for arm in ("public","teacher","generic","feedback"):
                    field=b["conditions"][arm]
                    assert field["index"]==len(y["prompts"][arm])+k-1
                    key=f"{i}_relation_{arm}";seen.add(key)
                    z=f.get_tensor(key).double()
                    assert z.shape==(152064,) and z.isfinite().all()
                    v[arm]=float(z[new]-z[old])
                    p=z.softmax(0)
                    assert abs(v[arm]-field["delta"])<1e-4
                    assert abs(float(p[new].log())-field["new"])<1e-4
                    assert abs(float(p[old].log())-field["old"])<1e-4
                    v[arm+"_diff"]=float(p[new]-p[old])
                    v[arm+"_top"]=int(z.argmax())
                v.update(primary=v["feedback"]-v["generic"],secondary=v["feedback"]-v["teacher"],
                         kd=v["feedback_diff"]-v["public_diff"])
                pairs.append(v)
        assert set(f.keys())==seen
    assert len(pairs)==(2 if cfg["smoke"] else 21)
    lines(job/"measured.jsonl",pairs)
    stats={} if cfg["smoke"] else relation_effects(pairs,tasks,table)
    lock=dict(local_reference=sha(local_probe(cfg)/"verified.json"),source=source,technical=cfg["smoke"],forward=len(tasks),n=len(pairs),stats=stats,parent=BASE,
              steps=0,fit=0,dev=0,api=0,bind=sha(job/"payload/bind.json"),pairs=sha(job/"measured.jsonl"),
              seconds=done["elapsed"],raw=sha(res/"decisions.safetensors"))
    dump(job/"verified.json",lock)
    print(job.name,len(tasks),len(pairs),stats.get("all"))


def check_revisit(job):
    import torch
    from .revisit import effects
    torch.set_num_threads(1)
    from safetensors import safe_open
    c=read(job/"payload/bind.json")
    assert c["sha"]["gpu.py"]==sha(SRC/"revisit_gpu.py") and c["protocol"]==sha(PROTOCOL)
    labels=[v["folder"] for v in c["models"].values()]
    more=c.get("more")
    items,ad=cases(labels,c["smoke"],more)
    assert rows(job/"payload/inputs.jsonl")==items and ad==c["models"]
    v=job/"result";done=read(v/"done.json")
    assert done["models"]==ad and done["steps"]==done["gradients"]==0 and done["teacher"]==BASE
    by={k:rows(v/(k+".jsonl")) for k in ALL}
    assert done["n"]==len(items) and all(len(ls)==len(items) for ls in by.values())
    rec=[];seen=set();old=0;anchors={}
    origin=local_probe(c)/"result/decisions.safetensors"
    with safe_open(v/"positions.safetensors",framework="pt",device="cpu") as f,safe_open(origin,framework="pt",device="cpu") as ref:
        for x in items:
            i=x["i"]
            for k,ls in by.items():
                z=ls[i]
                assert (z["i"],z["id"],z["prompt"])==(i,x["id"],prompt(x["public"]))
                assert z["base_kl"]>-1e-5 and len(z["positions"])==len(x["cuts"])
            for t in x["cuts"]:
                a,b=t["a"],t["b"]
                margins={}
                for k,ls in by.items():
                    u=ls[i]["positions"][t["num"]]
                    assert u["index"]==len(ls[i]["prompt"])+len(t["pre"])-1
                    name=f'{k}_{i}_{t["num"]}'
                    assert u["name"]==name
                    g=f.get_tensor(name)
                    assert g.numel()==152064 and g.isfinite().all()
                    seen.add(name)
                    assert u["top"]==g.argmax().item()
                    assert float(g[a])==u["new"] and float(g[b])==u["old"]
                    margins[k]=float(g[a])-float(g[b])
                    assert margins[k]==u["margin"]
                    if k=="base":
                        for key in ("action","local"):
                            if key in t["sources"]:
                                assert torch.equal(g,ref.get_tensor(f"{i}_{key}_public"))
                                old+=1
                rec.append(dict(i=i,id=x["id"],num=t["num"],sources=t["sources"],k=len(t["pre"]),a=a,b=b,margins=margins))
        assert seen==set(f.keys()) and len(seen)==done["records"]
    extra=0
    if more:
        from .localmath import match
        assert c["supplemental"]==sha(R/more/"verified.json")
        pairs,path=match(more)
        with safe_open(v/"positions.safetensors",framework="pt",device="cpu") as f,safe_open(path,framework="pt",device="cpu") as ref:
            for t in rec:
                if "relation" not in t["sources"]: continue
                i=t["i"]
                assert t["margins"]["base"]==pairs[i]["public"]
                assert torch.equal(f.get_tensor(f"base_{i}_{t['num']}"),ref.get_tensor(f"{i}_relation_public"))
                extra+=1
        if not c["smoke"]:assert extra==len(pairs)==21
    for arm,ls in by.items():
        anchors[arm]=dict(n=len(ls),mean=statistics.mean(z["base_kl"] for z in ls),
                            changes=sum(t["anchor_top"]!=z["anchor_top"] for t,z in zip(by["base"],ls,strict=True)))
    if not c["smoke"]: assert old==42
    ids=[t["question"] for t in rows(R/"probe.jsonl")][:len(items)]
    result={k:effects(rec,ids,k) for k in ["union","action","local",*ARMS]}
    if more:
        result["relation"]=effects(rec,ids,"relation")
    lines(job/"margins.jsonl",rec)
    meta=dict(local_reference=sha(local_probe(c)/"verified.json"),labels=labels,technical=c["smoke"],api=0,steps=0,dev=0,fit=0,forward=len(items),anchors=anchors,
              rows=sha(job/"margins.jsonl"),prior_match=old,logits=len(seen),effects=result,seconds=done["seconds"],
              supplementary_match=extra,more=more)
    dump(job/"verified.json",meta)
    print(job.name,len(items),old,len(seen),flush=True)
    return meta


def check_live(folder,cfg,table,work):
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
    duplicate=rows(d/"second_teacher.jsonl")
    assert len(duplicate)==len(work)
    for j,(current,copy,x) in enumerate(zip(outputs["teacher"],duplicate,work,strict=True)):
        assert j==copy["i"] and copy["at"]==x["path"][x["first"]]
        prior_gap(current,copy)
    gaps=[]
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
                    assert math.isfinite(err)
                    gaps.append(dict(i=i,logprob_bupt=u["teacher_feedback"][1],logprob_laptop=r["first_lp"],
                                     difference=err,inside_bupt_tolerance=bool(err<5e-5)))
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
    assert len(gaps)==len(delta)
    lines(folder/"device_gaps.jsonl",gaps)
    v=dict(technical=cfg["smoke"],spec=spec(),api=0,steps=0,fit=0,forward=len(work),dev=0,
       records=len(seen),eligible=sum(t["math"] for t in table),pairs=len(obs)//2,positions=sum(t["count"] for t in table),
       max_score_error=max(delta),matched_prior=sum(t["inside_bupt_tolerance"] for t in gaps),prior_attempts=len(delta),
       repeat_on_same_machine=len(duplicate),remote_comparison=sha(folder/"device_gaps.jsonl"),max_active_gap=max(overlap),
       seconds=done["seconds"],row=sha(folder/"measured.jsonl"),logits=sha(d/"positions.safetensors"),
       stats=aggregate(obs) if not cfg["smoke"] else {})
    dump(folder/"verified.json",v)
    print(folder.name,v["forward"],v["pairs"],v["max_active_gap"],v["max_score_error"])
