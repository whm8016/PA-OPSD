"""Where the supervision actually landed. Local diagnostics only. No checkpoint loading."""
import math
import sys
import re
from collections import Counter
from statistics import mean
from . import (SRC, FIT, DEV, R, read, sha, rows, lines, dump, hidden, BASE)
from .signals import get_positions
from ..dk_teacher128 import qid
from ..tutor_harness20.design import tokenizer
from ..tutor_transfer20 import ARM as TRAINED

ARM = {**TRAINED,"r0":R/"r0_fit01","r1":R/"r1_fit01"}

def exposure(values,index):
    assert len(index)==len(set(index))
    assert all(0<=k<len(values) for k in index)
    z=math.fsum(values)
    assert z>0 and all(math.isfinite(v) and v>=0 for v in values)
    part=math.fsum(values[i] for i in index)
    return dict(n=len(index),norm=part,fraction=part/z)

def first_divergence(a,b):
    # At the position of the first difference the causal input is still identical.
    return next((k for k,(u,v) in enumerate(zip(a,b)) if u!=v),min(len(a),len(b)))

def summarize_step(x,r,dec):
    assert x["id"]==r["id"]
    g=r["kl_gradient"]
    cg=r["ce_gradient"]
    tok=tokenizer()
    decode=lambda z:tok.decode(z,skip_special_tokens=False)
    assert len(g)==len(r["tokens"]) and len(cg)==len(r["gold"])
    assert tok.encode(x["content"],add_special_tokens=False).ids+[151645]==r["gold"]
    m=get_positions(decode,r["tokens"],qid(x))
    gold=get_positions(decode,r["gold"],qid(x))
    n=len(g)
    if dec is not None:
        assert dec["tokens"]==r["tokens"] and dec["marks"]==m
        ix=set(dec["marked"])
    else:
        ix=set()
    cut=first_divergence(r["tokens"],r["gold"])
    marks=dict(first8=list(range(min(n,8))),number=m["evidence"],operator=m["operator"],
               highlighted=sorted(ix),both_digit=sorted(k for k in ix if k in m["evidence"]),
               both_math=sorted(k for k in ix if k in m["operator"]),
               common=list(range(min(n,len(cg),cut+1))))
    return dict(id=x["id"],qid=qid(x),n=n,ce_n=len(cg),norm=math.fsum(g),ce_norm=math.fsum(cg),
                kd_loss=r["kl"],ce_loss=r["ce"],shared=min(n,len(cg),cut+1),
                ce_number=exposure(cg,gold["evidence"]),ce_operators=exposure(cg,gold["operator"]),
                kd={a:exposure(g,v) for a,v in marks.items()},
                first8_number=any(i<8 for i in m["evidence"]),first8_operator=any(i<8 for i in m["operator"]),
                head_digits=sum(i<8 for i in m["evidence"]),head_operations=sum(i<8 for i in m["operator"]),
                ends_eos=r["tokens"][-1] in (151643,151645),max_length=len(g)==192)

def collect(k):
    job=ARM[k]
    ack=read(job/"verified.json")
    cfg=read(job/"payload/bind.json")
    assert cfg["parent"]==BASE and not cfg["smoke"] and len(rows(job/"payload/fit.jsonl"))==128
    z=job/"result"
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and all(sha(job/name)==v for name,v in ret["files"].items())
    fit=rows(FIT)
    stats=rows(z/"supervision.jsonl")
    decisions=rows(z/"decision.jsonl") if (z/"decision.jsonl").exists() else [None]*128
    logs=rows(z/"rollouts.jsonl")
    record=[summarize_step(x,r,m) for x,r,m in zip(fit,logs,decisions,strict=True)]
    assert len(record)==128 and len(stats)==32
    assert all(t["teacher_gradients"]==0 and t["student_change"]>0 and t["deterministic"] for t in stats)
    report=dict(n=len(record),arm=k,verified=sha(job/"verified.json"),teachers=cfg["parent"],
                tokens=sum(x["n"] for x in record),eos=sum(x["ends_eos"] for x in record),
                ce_tokens=sum(x["ce_n"] for x in record),shared=sum(x["shared"] for x in record),
                num_in_head=sum(x["first8_number"] for x in record),math_in_head=sum(x["first8_operator"] for x in record),
                digit_positions_in_head=sum(x["head_digits"] for x in record),
                op_positions_in_head=sum(x["head_operations"] for x in record),
                ce_grad=mean(t["ce_norm"] for t in stats),kd_grad=mean(t["kd_norm"] for t in stats),
                cos=mean(t["cosine"] for t in stats),negative_cos=sum(t["cosine"]<0 for t in stats),
                clipped=sum(t["joint_norm"]>1 for t in stats),first_batch_kd=stats[0]["kd_norm"],
                loss_kd=mean(x["kd_loss"] for x in record),loss_ce=mean(x["ce_loss"] for x in record))
    assert math.isclose(report["kd_grad"],ack.get("mean_kd",report["kd_grad"]))
    report["audit"]=run_checks(k,job,logs,stats)
    for target in record[0]["kd"]:
        a=[x["kd"][target] for x in record]
        report[target]=dict(tokens=sum(v["n"] for v in a),hits=sum(bool(v["n"]) for v in a),
            fraction=mean(v["fraction"] for v in a),pooled=math.fsum(v["norm"] for v in a)/math.fsum(x["norm"] for x in record))
    if k=="b7":
        lengths=[len(v["marked"]) for v in decisions]
        report["entropy"]=dict(tokens=sum(lengths),mean_kl_reverse=mean(v["reverse"] for v in decisions),
            mean_extra=mean(v["add_fkl"] for v in decisions),
            teacher_top16_mass=mean(v["coverage"][i] for v in decisions for i in v["marked"]))
    return report,record


def run_checks(key,job,logs,stats):
    pilot=ARM["b0"]/"result"
    refs=rows(pilot/"rollouts.jsonl")
    result=job/"result"
    done=read(result/"done.json")
    assert done["teacher"]==BASE and done["steps"]==32 and done["params"]==392
    assert len(done["norms"])==196 and all(v["frobenius"]>0 for v in done["norms"].values())
    assert sha(job/"payload/dev.jsonl")==sha(DEV)
    command=read(job/"launched.json")["command"]
    access=[read(f) for f in sorted(R.glob("access*/access.json")) if
            sha(f)==read(f.parent/"verified.json")["sha"]==sha(f.parent/"echo.json") and
            "experiment-"+read(f)["uuid"]+".lock" in command]
    assert len(access)==1
    who=access[0]
    if (job/"device.json").exists():
        dev=read(job/"device.json")
        assert all(dev[q]==who[q] for q in ("port","uuid"))
    left=rows(result/"responses.jsonl")
    right=rows(pilot/"responses.jsonl")
    assert all(all(x[m]==y[m] for m in ("id","prompt","prediction"))
               for x,y in zip(left,right,strict=True)) and len(left)==140
    assert all(all(x[m]==y[m] for m in ("id","prompt","gold")) and x["prompt"]!=x["teacher"]
               for x,y in zip(logs,refs,strict=True))
    changed=sum(x["teacher"]!=y["teacher"] for x,y in zip(logs,refs,strict=True))
    assert not changed or key in ("live","always","select","brief")
    a=314 if key in ("r0","r1") else 42
    control=logs if key=="b0" else rows(ARM["r0" if a==314 else "b0"]/"result/rollouts.jsonl")
    assert [x["tokens"] for x in logs[:4]]==[x["tokens"] for x in control[:4]]
    rollsteps=rows(result/"steps.jsonl")
    for j,(s,t) in enumerate(zip(stats,rollsteps,strict=True)):
        assert t["batch"]==s["number"]==s["step"]==j+1 and s["seed"]==a+j*4
        assert s["batch"]==t["active_groups"]==4 and s["lr"]==5e-5 and s["student_tensors"]==392
        assert t["updated"] and t["base_equal"] and t["logit_delta"]>0
        assert t["direct_grad"]==logs[4*j]["kl_gradient"]
        assert t["tokens"]==sum(len(r["tokens"]) for r in logs[4*j:4*j+4])
        assert math.isclose(t["grad"],s["joint_norm"],rel_tol=1e-4)
    skip=0
    if key in ("mask","placebo"):
        for r,plan in zip(logs,rows(job/"payload/mask.jsonl"),strict=True):
            skip+=len(plan["drop"])
            assert all(r["ce_gradient"][pos]==0 for pos in plan["drop"])
        assert skip==275
    return dict(port=who["port"],device_file=(job/"device.json").exists(),
                steps=32,train=len(logs),dev=len(left),teacher_changed_prompts=changed,seed=a,
                student=sha(result/"adapter/adapter_model.safetensors"),teacher=BASE,ce_skipped=skip,
                ce_active=sum(len(r["gold"]) for r in logs)-skip,
                effective_l2=math.sqrt(sum(v["frobenius"]**2 for v in done["norms"].values())),
                first_update=stats[0]["student_change"],seconds=done["seconds"],peak=done["peak"],tensors=392,
                empty=sum(not x["content"].strip() for x in left),
                exact_answers_vs_b0=sum(x["tokens"]==y["tokens"] for x,y in zip(left,right,strict=True)))

def main():
    hidden()
    tag,*names=sys.argv[1:]
    assert re.fullmatch("[a-z0-9_]+",tag) and names and set(names)<=set(ARM)
    dest=R/tag
    dest.mkdir()
    report={}
    for k in names:
        meta,info=collect(k)
        lines(dest/(k+".jsonl"),info)
        report[k]=meta
        print(k,meta["tokens"],meta["kd_grad"],meta["first8"],meta["number"],meta["operator"],flush=True)
    dump(dest/"summary.json",report)
    dump(dest/"verified.json",dict(names=names,steps=0,api=0,version=sha(SRC/"placement.py"),
        signals=sha(SRC/"signals.py"),files={f.name:sha(f) for f in dest.iterdir()}))

if __name__=="__main__":main()
