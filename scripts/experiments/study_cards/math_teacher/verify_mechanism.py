"""Offline, independent file/route/gradient/weight checks before accepting any mechanism checkpoint."""
import hashlib,math
from collections import Counter,defaultdict
from tokenizers import Tokenizer
from safetensors.numpy import load_file
import numpy as np
from . import ROOT
from .support import validate,keyed
from .ship import pin
from .mechanism import TRAIN,chosen,schedule
from .routes import verify_fixed
from ..math_state.panel import TOKENIZER,encode
from ...tutor_repair.task import read,write,digest,rows,add

def signature(path):
    h=hashlib.sha256()
    weights=load_file(str(path))
    assert len(weights)==392
    for k,w in sorted(weights.items()):
        assert k.endswith((".lora_A.weight",".lora_B.weight")) and w.dtype==np.float32 and np.isfinite(w).all()
        name=k.removesuffix(".weight")+".default.weight"
        h.update(name.encode())
        h.update(w.tobytes())
    return h.hexdigest()

def audit_text(tok,s,cfg,x):
    y=s["tokens"]
    assert len(y)<=192 and set(y[:-1]).isdisjoint(cfg["stops"])
    assert s["ended"]==bool(y and y[-1] in cfg["stops"]) and tok.decode(y)==s["content"]
    assert s["prompt"]==x["prompt"]

def direct(rec,n):
    v=rec["gradient"]
    assert len(v)==n and all(a>=0 and math.isfinite(a) for a in v)
    assert sum(a>0 for a in v)==rec["positive"]>0
    assert 0<=rec["relative_error"]<.012
    return rec["positive"]

def run(out,name):
    p,r,spec,cfg,done=validate(name)
    tok=Tokenizer.from_file(str(TOKENIZER))
    stage=spec["stage"]
    assert spec["plan"]==digest(ROOT/"小样本机制验证.md")
    assert cfg["training"] and cfg["trainable"]>0 and cfg["checkpoint"] and cfg["dropout"]==0 and cfg["gen"]["top_k"]==20
    assert spec["cap"]==192 and spec["batch"]==2 and spec["lr"]==5e-5
    assert read(r/"repro.json")==dict(strict=True,cublas=":4096:8",benchmark=False)
    if stage=="short":
        duplicate=read(r/"replay"/"compare.json")
        assert duplicate["live"]==duplicate["fixed"]==done["checkpoints"]["live_42"]["weights"]
        for u,v in zip(rows(r/"rollouts.jsonl"),rows(r/"replay"/"rollouts.jsonl"),strict=True):
            assert {k for k in u if u[k]!=v[k]}=={"key","arm"}
        original=rows(r/"steps.jsonl")[0]
        replay=rows(r/"replay"/"steps.jsonl")[0]
        assert all(original[f]==replay[f] for f in ("grad_norm","before","after","loss","seed"))
    protocol=read(pin(name,"protocol.json"))
    assert all(spec[k]==v for k,v in protocol.items())
    assert all(spec[k]==v for k,v in read(pin(name,"schedule.json")).items())
    assert digest(p/"training.jsonl")==spec["examples"]
    records={x["i"]:x for x in rows(p/"training.jsonl")}
    assert list(records)==list(TRAIN)
    safe=chosen()
    full=keyed("quote_panel02")
    for i,t in records.items():
        assert t["target"]==tok.encode(t["example"],add_special_tokens=False).ids+[151645]
        assert t["example"]==safe[i]["draft"] and t["public"]==full[i]["raw"]["public"]
        assert t["teacher"]==full[i]["quote"]["public"] and t["prompt"]==full[i]["raw"]["prompt"]
        assert t["teacher_ids"]==full[i]["quote"]["prompt"] and "备课" not in str(t["public"])
    msgs=read(p/"notes.json") if spec.get("feedback") else None
    logs=rows(r/"steps.jsonl")
    roll=rows(r/"rollouts.jsonl")
    assert len(roll)==2*len(logs)==2*done["steps"]
    assert done["steps"]==sum(len(s) for s in spec["orders"].values())*len(spec["variants"])
    checkpoints={}
    metrics={}
    by={}
    for seed,steps in spec["orders"].items():
        assert steps==schedule(int(seed),2 if stage=="g2" else 1,stage=="short")
        for a in spec["variants"]:
            tag=a+"_"+seed
            meta=done["checkpoints"][tag]
            stepslog=[x for x in logs if x["key"]==tag]
            assert len(stepslog)==meta["steps"]==len(steps)
            assert all(digest(r/tag/f)==v for f,v in meta["files"].items())
            assert meta["files"]["adapter_config.json"]==spec["parent"]["adapter_config.json"]
            assert signature(r/tag/"adapter_model.safetensors")==meta["weights"]
            diff=read(r/(tag+".json"))
            assert len(diff["tensors"])==392 and len(diff["products"])==196
            assert diff["active_products"]>0 and diff["updated"]>0 and diff["l2"]>0 and diff["effective_l2"]>0
            if spec["parents"]:
                ref=spec["parents"][("live" if a in ("sham","updated") else a)+"_"+seed]
                before=ref["weights"]
            else:before=spec["snapshot"]
            assert meta["parent"]==before
            m=Counter()
            for j,(step,job) in enumerate(zip(stepslog,steps,strict=True),1):
                assert step["step"]==j and step["seed"]==job["seed"] and step["before"]==before!=step["after"]
                assert step["teacher"]==spec["snapshot"] and step["active"]>0 and 0<step["grad_norm"]<math.inf
                assert step["lr"]==spec["lr"] and math.isfinite(step["loss"])
                block=[x for x in roll if x["key"]==tag and x["step"]==j]
                assert [t["i"] for t in block]==job["ids"]
                assert abs(step["loss"]-sum(t["loss"] for t in block)/2)<1e-6
                for t in block:
                    x=records[t["i"]]
                    assert t["student"]==before and t["teacher_frozen"]==spec["snapshot"] and t["seed"]==job["seed"]
                    assert t["target"]==x["target"] and t["prompt"]==x["prompt"]
                    assert t["arm"]==a and t["a"]==(1 if a=="ce" else .5)
                    assert abs(t["loss"]-t["a"]*t["ce"]-(1-t["a"])*t["kl"])<1e-6
                    assert 0<=t["ce"]<math.inf and -1e-6<=t["kl"]<math.inf
                    m["ce_direct"]+=direct(t["ce_grad"],len(t["target"]))
                    m["ce"]+=len(t["target"])
                    if a=="ce":
                        assert t["kl"]==0 and t["kl_grad"]==t["tokens"]==t["teacher"]==t["generator"]==None
                    else:
                        assert step["max_teacher_logit_change"]==0 and step["max_student_logit_change"]>0
                        assert t["generator"]==(spec["snapshot"] if a=="fixed" else before)
                        teacher=x["teacher_ids"]
                        if a in ("sham","updated"):
                            msg=[dict(k) for k in x["teacher"]]
                            msg[-1]["content"]+="\n"+msgs[a][str(t["i"])]
                            teacher=encode(tok,msg)
                        assert t["teacher"]==teacher
                        audit_text(tok,t,cfg,x)
                        m["kl_direct"]+=direct(t["kl_grad"],len(t["tokens"]))
                        m["kl"]+=len(t["tokens"])
                        m["eos"]+=t["ended"]
                    by[tag,j,t["i"]]=t
                before=step["after"]
            assert before==meta["weights"] and before!=meta["parent"]
            checkpoints[tag]=dict(meta,trial=name)
            metrics[tag]=dict(**m,min_grad=min(x["grad_norm"] for x in stepslog),tensors=diff["updated"],
                         l2=diff["l2"],products=diff["active_products"],effective=diff["effective_l2"])
            print(tag,metrics[tag],flush=True)

    prefix_pairs={}
    for seed,steps in spec["orders"].items():
        for arm in ("fixed","updated","sham"):
            if arm not in spec["variants"]:continue
            diffs=[]
            for j,batch in enumerate(steps,1):
                for i in batch["ids"]:
                    u,v=by["live_"+seed,j,i],by[arm+"_"+seed,j,i]
                    assert all(u[k]==v[k] for k in ("target","prompt","seed"))
                    if arm=="fixed":
                        assert u["teacher"]==v["teacher"]
                    elif j==1:
                        assert u["student"]==v["student"]
                    if j==1 and (stage=="g1" or arm!="fixed"):
                        assert u["generator"]==v["generator"] and u["tokens"]==v["tokens"]
                        if arm=="fixed":assert u["kl"]==v["kl"] and u["ce"]==v["ce"]
                    diffs.append(u["tokens"]!=v["tokens"])
            if stage=="g1" and arm=="fixed":
                assert checkpoints["fixed_"+seed]["parent"]==checkpoints["live_"+seed]["parent"]
                first=[x["after"] for x in logs if x["key"] in ("fixed_"+seed,"live_"+seed) and x["step"]==1]
                assert len(set(first))==1
            prefix_pairs[arm+"_"+seed]=dict(n=len(diffs),changed=sum(diffs))
    if stage!="g2":
        gen=rows(r/"training_read.jsonl")
        expected=Counter(["before","after"]*2 if stage=="short" else ["live_42","live_314"]*6)
        assert Counter(t["label"] for t in gen)==expected
        assert len(set((t["i"],t["label"]) for t in gen))==len(gen)
        for t in gen:
            audit_text(tok,t,cfg,records[t["i"]])
            add(out/"samples.jsonl",t)
        route=verify_fixed(out,gen)
    else:
        for x in records.values():add(out/"samples.jsonl",dict(i=x["i"],q=x["q"],prediction=x["prediction"]))
        route=verify_fixed(out,list(records.values()))
    receipt=dict(name=name,stage=stage,protocol=protocol,api=0,steps=len(logs),n=len(roll),checkpoints=checkpoints,
               fixed=done["fixed"],peak=done["peak"],elapsed=done["elapsed"],metrics=metrics,comparison=prefix_pairs,
               source=read(r/"load_check.json"),diagnosis=route,archive=digest(ROOT/name/"return.tar"),
               independent_first_step_repeats=int(stage=="short"),strict_determinism=True)
    write(out/"verified.json",receipt)
    print("verified",len(logs),len(roll),done["peak"],prefix_pairs,flush=True)
