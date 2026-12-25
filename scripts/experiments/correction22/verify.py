"""Independently rebuild each target, reason, causal position and paired dev readout from returned artifacts."""
import math,sys,re
from pathlib import Path
from collections import Counter
from statistics import mean
from . import R,P,BASE,DK,UUID,SRC,sha,rows,read,lines,dump,ARMS
from .data import make_fit
from .edit import digest,feedback,job as make_task
from .approval import answers
from .broker import response,request_key
from .panel import get_plan
from ..expert21 import EOS,engine,encode,prompt
from ..opd_evolution_research.content_deck import ARCH,REFERENCE
from ..opd_evolution_research.endpoint import measure
from ..tutor_loss20 import R as PRIOR

def checked_norm(z,key,w,k,n,plen):
    piece=z[key]
    if not w:
        assert piece is None
        return 0
    assert piece["cut"]==piece["masked"]==k and piece["first_index"]==plen+k-1
    assert piece["count"]==n-k and piece["weights"]==w and len(piece["gradient"])==piece["shape"][0]==n
    assert piece["shape"][1]==152064 and all(v==0. for v in piece["gradient"][:k])
    assert piece["relative"]<.015 or piece["absolute"]<2e-7
    assert piece["logit_norm"]>0 and piece["at_cut"]>0
    assert all(math.isfinite(v) and v>=0 for v in piece["gradient"][k:])
    assert math.isclose(w*piece["raw"]/4,piece["loss"],rel_tol=1e-5,abs_tol=1e-8)
    return n-k

def verify(job):
    p=job/"payload"; v=job/"result"
    cfg=read(p/"bind.json");key=cfg["key"];sm=cfg["smoke"]
    assert all(sha(p/f)==h for f,h in cfg["sha"].items())
    assert sha(R/"plan.json")==cfg["plan"] and get_plan()["parent"]==cfg["parent"]==BASE
    assert read(job/"device.json")["uuid"]==cfg["uuid"]
    assert read(job/"launched.json")["sha"]==sha(job/"send.tgz")
    ret=read(job/"returned.json")
    assert ret["exit"]==0 and ret["archive"]==sha(job/"return.tar")
    assert all(sha(job/f)==h for f,h in ret["files"].items())
    assert all(sha(SRC/f)==h for f,h in cfg["client"].items())
    assert rows(p/"fit.jsonl")==make_fit() and sha(p/"dev.jsonl")==sha(P/"dev.jsonl")
    n=4 if sm else 128;m=4 if sm else 140
    a,b=ARMS[key];assert cfg["weights"]==[a,b]
    fit=make_fit()[:n]
    dev=rows(p/"dev.jsonl")[:m]
    steps=rows(v/"steps.jsonl")
    done=read(v/"done.json")
    assert done["params"]==392 and done["steps"]==len(steps)==n//4 and done["teacher"]==BASE
    assert done["seed"]==42 and len(done["norms"])==196 and all(q["frobenius"]>0 for q in done["norms"].values())
    assert read(v/"reloaded.json")==dict(exact=True,arm=key,steps=n//4,deterministic=True)
    rolled=rows(v/"rollouts.jsonl")
    assert len(rolled)==n
    baseline=rows(PRIOR/"b1_fit01/result/rollouts.jsonl")[:4]
    assert all(w["tokens"]==o["tokens"] and w["prompt"]==o["prompt"] and w["id"]==o["id"]
               for w,o in zip(rolled[:4],baseline,strict=True))
    detail=[]
    for j,s in enumerate(steps):
        num=j+1
        assert s["batch"]==num and s["seed"]==42+4*j and s["lr"]==5e-5 and s["n"]==4
        assert s["teacher_gradients"]==0 and s["teacher_equal"] and s["anchor_logit_change"]>0
        assert s["student_change"]>0 and s["grad"]>0 and s["tensors_changed"]>0 and s["before"]!=s["after"]
        if j: assert steps[j-1]["after"]==s["before"]
        cn,kn=s["ce_norm"],s["kl_norm"]
        assert (cn>0)==bool(a) and (kn>0)==bool(b)
        if cn and kn:
            cos=(s["grad"]**2-cn*cn-kn*kn)/(2*cn*kn)
            assert abs(cos-s["cosine"])<2e-4
        else:
            assert s["cosine"] is None and math.isclose(cn+kn,s["grad"],rel_tol=2e-5)
        sub=job/"live"/f"{num:02d}"
        wire=v/"wire"/f"{num:02d}"
        request=read(wire.with_suffix(".ask")); ack=read(wire.with_suffix(".reply"))
        assert request==read(sub/"request.json") and ack==read(sub/"reply.json")
        assert ack["request"]==digest(request) and ack["sha"]==digest(ack["answers"])
        assert request["step"]==num and request["student"]==s["before"] and request["bind"]==digest(cfg)
        assert request["stage"]==key and request["seed"]==42+4*j
        assert read(sub/"sent.json")["reply"]==sha(sub/"reply.json")
        tasks=read(sub/"tasks.json"); reviews=read(sub/"reviews.json")
        assert answers(tasks,reviews,fit)==ack["answers"]
        assert len(tasks)==len(ack["answers"])==len(reviews)==4
        assert s["accepted"]==sum(y["accepted"] for y in ack["answers"])
        assert math.isclose(sum(x["loss"] for x in rolled[4*j:4*j+4]),s["loss"],abs_tol=1e-6)
        for l,(q,t,r,y) in enumerate(zip(request["queries"],tasks,reviews,ack["answers"],strict=True)):
            i=4*j+l
            x=fit[i];z=rolled[i]
            assert make_task(x,q["tokens"],i)==t and z["binding"]==y["binding"]==q["binding"]==t["binding"]
            assert z["review"]==y["review"]==r["key"]==request_key(t)
            assert x["id"]==q["id"]==z["id"]==t["id"] and z["i"]==q["i"]==i
            assert z["prompt"]==q["prompt"]==prompt(x["public"]) and z["tokens"]==q["tokens"]
            assert z["accepted"]==y["accepted"] and z["step"]==num
            assert z["teacher"]==prompt(feedback(x,y["edit"]))==y["teacher"] and z["teacher"]!=z["prompt"]
            e=y["edit"]
            if e:
                k=e["k"];gold=e["gold"];path=q["tokens"][:k+1]
                assert z["template"]=="corrected" and y["category"]=="Y"
                assert path[:-1]==gold[:k] and gold[k]!=path[k] and (gold[k],path[k])==(e["a"],e["b"])
                assert not any(w in (151643,151644,151645) for w in gold)
                assert engine().decode(gold)==e["text"] and t["draft"]["content"][:e["span"]["chars"][0]]+r["outcome"]["raw"]["fix"]==e["text"]
                assert e["why"] not in x["public"][-1]["content"]
            else:
                k=0;gold=encode(x["content"])+[EOS];path=q["tokens"]
                assert z["template"]=="fallback"
            assert z["gold"]==gold and z["kl_path"]==path and z["k"]==k
            assert z["teacher_index"]==len(z["teacher"])+k-1 and z["student_index"]==len(z["prompt"])+k-1
            ce=checked_norm(z,"ce",a,k,len(gold),len(z["prompt"]))
            kl=checked_norm(z,"kl",b,k,len(path),len(z["prompt"]))
            assert math.isclose(z["loss"],sum(z[c]["loss"] for c in ("ce","kl") if z[c]),abs_tol=1e-7)
            rec=dict(i=i,id=x["id"],q=t["qid"],step=num,category=y["category"],accepted=bool(e),decision=r["outcome"]["decision"],
                ce=ce,kl=kl,cut=k,draft=len(q["tokens"]),binding=z["binding"],loss=z["loss"])
            if e:
                diff=lambda h:z[h][0]-z[h][1]
                rec.update(kind=e["type"],quote=e["quote"]["quote"],why=e["why"],target=e["text"],old=e["b"],new=e["a"],
                           teacher_gain=diff("teacher_feedback")-diff("teacher_plain"),contrast=diff("teacher_feedback"),
                           student=diff("student"),dot=z["ce_kl_logit_dot"],direction=z["feedback_logit_direction"])
            detail.append(rec)
    if sm:assert 0<sum(x["accepted"] for x in detail)<4
    if not sm:
        prior=R/job.name.replace("_fit","_smoke")
        assert read(prior/"payload/bind.json")==dict(cfg,smoke=True)
        assert steps[0]==rows(prior/"result/steps.jsonl")[0]
        assert rolled[:4]==rows(prior/"result/rollouts.jsonl")
    out=rows(v/"responses.jsonl")
    base=rows(DK/"demo01/result/responses.jsonl")[:m]
    assert len(out)==len(dev)==m
    for x,y,z in zip(dev,out,base,strict=True):
        assert x["id"]==y["id"]==z["id"] and x["prediction"]==y["prediction"]==z["prediction"]
        assert y["prompt"]==z["prompt"]==prompt(x["public"]) and set(x)=={"id","public","prediction"}
        assert y["content"]==engine().decode(y["tokens"]) and len(y["tokens"])<=192
    assert sha(ARCH/"gold.jsonl")==REFERENCE
    golds={x["_key"]:x["diagnosis"] for x in rows(ARCH/"gold.jsonl")}
    diag=measure([golds[x["id"]] for x in out],[x["prediction"] for x in out])
    if not sm: assert diag["correct"]==111 and diag["n"]==140 and diag["empty"]==0
    if not (job/"detail.jsonl").is_file():lines(job/"detail.jsonl",detail)
    assert rows(job/"detail.jsonl")==detail
    edits=[r for r in detail if r["accepted"]]
    report=dict(key=key,smoke=sm,n=m,fit=n,steps=n//4,accepted=len(edits),deterministic=True,sha=sha(v/"responses.jsonl"),
        student=sha(v/"adapter/adapter_model.safetensors"),unmodified_teacher=BASE,reloaded=True,uuid=cfg["uuid"],
        categories=dict(Counter(w["category"] for w in detail)),kinds=dict(Counter(w["kind"] for w in edits)),
        ce=sum(x["ce"] for x in detail),kl=sum(x["kl"] for x in detail),edited_ce=sum(x["ce"] for x in edits),edited_kl=sum(x["kl"] for x in edits),
        min_change=min(x["student_change"] for x in steps),min_gradient=min(x["grad"] for x in steps),
        first_fingerprint=steps[0]["after"],start=steps[0]["before"],first_exact_replication=not sm,
        mean_cosine=mean(x["cosine"] for x in steps) if a and b else None,
        negative=sum(x["cosine"] is not None and x["cosine"]<0 for x in steps),
        teacher_gradients=0,diagnosis_fixed_offline=diag,diagnosis_calls=0,
        empty=sum(not w["content"].strip() for w in out),capped=sum(len(w["tokens"])==192 for w in out),
        detail=sha(job/"detail.jsonl"),bind=sha(p/"bind.json"),seconds=done["seconds"])
    if not (job/"verified.json").exists():dump(job/"verified.json",report)
    assert read(job/"verified.json")==report
    print("verified",job.name,n,m,len(edits),report["ce"],report["kl"],report["min_change"],flush=True)
    return report

if __name__=="__main__":
    for tag in sys.argv[1:]:verify(R/tag)
