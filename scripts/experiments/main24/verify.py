"""Independent local receipt for each training and public readout."""
import math
from collections import Counter

from ..dk_joint42 import G as JOINT
from ..opd_evolution_research.content_deck import ARCH, REFERENCE
from ..opd_evolution_research.endpoint import measure
from ..tutor_harness20.design import encode, ids, tokenizer
from . import DEV, FIT, J, OLD, R, START, TEACHER, UUID, dump, read, rows, sha
from .execute import validate_inputs


def returned(job):
    if (job/"local_launch.json").exists():
        from .desk import verify_local
        assert not (job/"launched.json").exists()
        verify_local(job)
        return sha(job/"returned.json")
    sent = read(job/"launched.json")
    ret = read(job/"returned.json")
    from .rejoin import NAME, ticket
    if NAME.fullmatch(job.name):
        ticket(job)
    assert sent["sha"] == sha(job/"send.tgz")
    assert sent["remote"] == ret["source"] == "opsd-bupt/runs/adaptive_"+R.name+"/"+job.name
    assert ret["exit"] == 0 and sha(job/"return.tar") == ret["archive"]
    assert all(sha(job/k)==v for k,v in ret["files"].items())
    return sha(job/"returned.json")


def check_predictions(entries, reference):
    assert len(entries) == len(reference) > 0
    for x,y,z in zip(entries,reference,rows(DEV)[:len(entries)],strict=True):
        assert x["id"] == y["id"] == z["id"]
        assert x["prediction"] == y["prediction"] == z["prediction"]
        assert x["prompt"] == y["prompt"] == encode(z["public"])
        seq=x["tokens"]
        assert len(seq)<=192 and not set(seq[:-1]) & {151643,151645}
        assert not seq or len(seq)==192 or seq[-1] in (151643,151645)
        assert tokenizer().decode(seq,skip_special_tokens=True)==x["content"]
    assert sha(ARCH/"gold.jsonl")==REFERENCE
    gold={x["_key"]:x["diagnosis"] for x in rows(ARCH/"gold.jsonl")}
    diag = measure([gold[x["id"]] for x in entries],[x["prediction"] for x in entries])
    if len(entries)==140:
        assert diag == read(OLD/"verified.json")["diagnosis_fixed_offline"]
    return diag


def check_updates(job, done):
    import torch
    from safetensors.torch import load_file
    before=JOINT/"uniform/adapter/adapter_model.safetensors"
    after=job/"result/adapter/adapter_model.safetensors"
    assert sha(before)==START and sha(after)==done["student"] not in (START, TEACHER)
    old, new = load_file(str(before)),load_file(str(after))
    assert old.keys()==new.keys() and len(old)==392
    torch.set_num_threads(1)
    assert sum(x.numel() for x in new.values())==20185088
    diff=[(new[k].double()-old[k].double()).norm().item() for k in old]
    assert all(0<d<math.inf for d in diff)
    f=[x["frobenius"] for x in done["norms"].values()]
    assert len(f)==196 and all(0<v<math.inf for v in f)
    return dict(tensors=len(diff), delta_l2=math.hypot(*diff), effective_l2=math.hypot(*f))


def verify(job):
    b=validate_inputs(job)
    receipt=returned(job)
    hw=read(job/"bind.json") if (job/"local_launch.json").is_file() else None
    if hw:
        assert hw["train"] and hw["local"]==b["key"]
    key,short=b["key"],b["smoke"]
    n,m=(4,4) if short else (128,140)
    out=job/"result"
    done=read(out/"done.json")
    assert done["parent"]==START and done["teacher"]==TEACHER and done["smoke"]==short
    assert done["seed"]==42 and done["params"]==392 and done["steps"]==n//4
    assert done["lr"]==5e-5 and done["weight_decay"]==0 and done["reload"]
    assert done["tokenizer_eos"]==151645 and set(done["stops"])=={151645,151643}
    movement=check_updates(job, done)
    step1=read(out/"step1.json")
    assert step1["params"]==392 and step1["numel"]==20185088 and step1["deterministic"]
    assert step1["cublas"]==":4096:8"
    steps=rows(out/"steps.jsonl")
    r=rows(out/"rollouts.jsonl")
    src=rows(job/"payload/fit.jsonl")
    old=rows(OLD/"result/rollouts.jsonl")
    assert len(steps)==n//4 and len(r)==n
    scales=[]
    comparisons=[]
    for i,(x,y,z) in enumerate(zip(src[:n],r,old[:n],strict=True)):
        assert x["id"]==y["id"]==z["id"]
        assert y["prompt"]==z["prompt"]==encode(x["public"])
        assert y["teacher"]==encode(x["teacher"])!=y["prompt"]
        assert y["input_shift_verified"] and y["offsets"]==[len(y["prompt"])-1, len(y["teacher"])-1]
        assert y["gold"]==z["gold"]==ids(x["content"])+[151645]
        assert y["keep"]==[1]*len(y["gold"])
        v=y["tokens"]
        assert 0<len(v)<=192 and not set(v[:-1]) & {151643,151645}
        assert len(v)==192 or v[-1] in (151643,151645)
        assert y["response"]==tokenizer().decode(v,skip_special_tokens=False)
        assert abs(y["weight"]-.5)<=2**-24
        assert y["loss"]==y["ce"]+y["weight"]*y["kl"]
        assert math.isfinite(y["loss"]) and y["ce_error"]<.012 and y["kl_error"]<.012
        a,e=y["kl_range"]
        if key in ("equal","control"):
            assert y["teacher"]==z["teacher"] and y["match"] is None
            if key=="control":
                assert hw and y["legacy_kl_readonly"]==y["kl"]
        else:
            from .window import locate
            assert locate(x,v,tokenizer())==y["match"]
        if key=="local" and y["match"]:
            assert (a,e)==(y["match"]["start"],y["match"]["end"])
        else:
            assert (a,e)==(0,len(v))
        ce,kg=y["ce_gradient"],y["kl_gradient"]
        assert len(kg)==len(v) and len(ce)==len(y["gold"]) and max(kg)>0 and max(ce)>0
        assert all(0<=t<math.inf for t in ce+kg) and not any(kg[:a]+kg[e:])
        if i<4:
            same=dict(tokens=v==z["tokens"],ce_gradient=ce==z["ce_gradient"],ce=y["ce"]==z["ce"])
            if key in ("equal","control"):
                same["legacy_kl"]=y["legacy_kl_readonly"]==z["kl"]
            comparisons.append(same)
            if not hw:
                assert all(same.values())
            if key=="equal" and all(same.values()):
                for head in (True,False):
                    kslice=slice(0,8) if head else slice(8,None)
                    original=math.hypot(*z["kl_gradient"][kslice])
                    if not original:
                        continue
                    measured=math.hypot(*kg[kslice])/original
                    expected=(len(v)+2*min(8,len(v))) / (len(v)*(3 if head else 1))
                    assert abs(measured/expected-1)<.015
                    scales.append(dict(i=i+1, head=head, observed=measured, expected=expected))
    for k,x in enumerate(steps):
        assert x["batch"]==k+1 and x["active_groups"]==4 and x["base_equal"] and x["updated"]
        assert 0<x["grad"]<math.inf and 0<x["logit_delta"]<math.inf
        assert x["direct_grad"]==r[k*4]["kl_gradient"]
        assert x["tokens"]==sum(len(y["tokens"]) for y in r[k*4:k*4+4])
    base=rows(J/"baseline.jsonl")[:m]
    if short:
        prev=rows(out/"before.jsonl")
        check_predictions(prev,base)
        same_base = sum(x["tokens"]==y["tokens"] for x,y in zip(prev,base,strict=True))
        if not hw:
            assert same_base==m
    else:
        pilot=R/job.name.replace("_fit","_smoke")
        assert read(pilot/"payload/bind.json")==dict(b,smoke=True)
        assert read(pilot/"result/step1.json")==step1
        assert rows(pilot/"result/steps.jsonl")==steps[:1] and rows(pilot/"result/rollouts.jsonl")==r[:4]
        if hw:
            assert read(pilot/"bind.json")["local_code"]==hw["local_code"]
    answers=rows(out/"responses.jsonl")
    diag=check_predictions(answers,base)
    report=dict(key=key, n=n, dev=m, seed=42, steps=len(steps), grad_min=min(x["grad"] for x in steps),
                grad_max=max(x["grad"] for x in steps), first_replayed=not short, first=step1,
                opening_multiplier=b["opening_multiplier"], legacy_gradient_ratios=scales,
                ce=sum(len(x["gold"]) for x in r), kl=sum(x["kl_range"][1]-x["kl_range"][0] for x in r),
                ce_nonzero=sum(v>0 for x in r for v in x["ce_gradient"]),
                kl_nonzero=sum(v>0 for x in r for v in x["kl_gradient"]),
                tokens=sum(len(x["tokens"]) for x in r),
                max_relative_error={k:max(y[k] for y in r) for k in ("ce_error","kl_error")},
                notes=sum(x["teacher"]!=y["teacher"] for x,y in zip(r,old[:n],strict=True)),
                matches=sum(x["match"] is not None for x in r),
                matched_kinds=dict(Counter(x["match"]["kind"] for x in r if x["match"])),
                teacher=TEACHER, start=START, student=done["student"], teacher_frozen=True, **movement,
                diagnosis_fixed_offline=diag, empty=sum(not x["content"].strip() for x in answers),
                cap=sum(len(x["tokens"])==192 for x in answers),
                no_stop=sum(not set(x["tokens"]) & {151643,151645} for x in answers),
                seconds=done["seconds"], peak=done["peak"], device=hw["uuid"] if hw else b["uuid"], api=0,
                returned=receipt, bind=sha(job/"payload/bind.json"), sha=sha(out/"responses.jsonl"))
    if hw:
        report.update(first_batch_vs_4090=comparisons,prior_public_identical=same_base if short else None,
                      actual_binding=sha(job/"bind.json"),backend=hw["backend"])
    p=job/"verified.json"
    if not p.exists():
        dump(p,report)
    assert read(p)==report
    return report
