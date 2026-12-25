"""Reuse the archived full-vocabulary teacher probe, with new immutable prompts."""
from collections import Counter
import math
import re
import shutil
import sys

from ..tutor_harness20.design import encode
from . import G, HERE, OLD, R, TEACHER, UUID, dump, lines, read, rows, sha
from .execute import submit
from .feedback import F, checked
from .run import parent
from .verify import returned

SRC=G/"probe_fit01/payload"
ORDER=["clean","generic","feedback"]
CODE={
    "boot.py":"9414236eef773e81033562040087e714b95a602c4b169c1685a0a0359af5e369",
    "probe_gpu.py":"a86d2f26aee6d16ab3301d74d1027e0fe54d28e3eb7c25c7d56c5a46d952a1fd",
    "code.zip":"96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
}


def package(job,sm):
    checked()
    p=job/"payload"
    p.mkdir(parents=True)
    for name,digest in CODE.items():
        assert sha(SRC/name)==digest
        shutil.copyfile(SRC/name,p/name)
    lines(p/"probe.jsonl",rows(F/"probe.jsonl")[:4 if sm else 128])
    b=dict(seed=42,parent=TEACHER,uuid=UUID,smoke=sm,conditions=ORDER,
           lock=sha(F/"locked.json"),sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/"bind.json",b)
    return b


def validate(job):
    checked()
    p=job/"payload"
    b=read(p/"bind.json")
    assert b["lock"]==sha(F/"locked.json") and b["conditions"]==ORDER
    assert b["uuid"]==UUID and b["parent"]==TEACHER and b["seed"]==42
    assert {k:sha(p/k) for k in CODE}==CODE
    assert all(sha(p/k)==h for k,h in b["sha"].items())
    assert rows(p/"probe.jsonl")==rows(F/"probe.jsonl")[:4 if b["smoke"] else 128]
    return b


def verify(job):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    b=validate(job)
    receipt=returned(job)
    short=b["smoke"]
    n=4 if short else 128
    out=job/"result"
    done=read(out/"done.json")
    assert done["steps"]==done["gradients"]==0 and done["teacher"]==TEACHER and done["n"]==n
    assert done["deterministic"]
    tasks=rows(job/"payload/probe.jsonl")
    actual=rows(out/"measurements.jsonl")
    keys=set()
    err=0
    positions=0
    with safe_open(out/"anchor.safetensors",framework="pt",device="cpu") as file:
        for x,y in zip(tasks,actual,strict=True):
            assert x["i"]==y["i"] and x["id"]==y["id"]
            assert list(y["conditions"])==ORDER
            for k,v in y["conditions"].items():
                p=encode(x["prompts"][k])
                assert p==v["prompt"]
                for side in ("sample","target"):
                    values=v[side]
                    ans=x[side]
                    assert values["first"]==len(p)-1 and values["last"]==len(p)+len(ans)-2
                    assert len(ans)==len(values["lp"]) and all(-math.inf<t<1e-5 for t in values["lp"])
                    positions+=len(ans)
                    err=max(err,max(abs(lp-u+lz) for lp,u,lz in
                                    zip(values["lp"],values["token_logit"],values["log_z"],strict=True)))
                    if x["i"]<=4:
                        name=f"{x['i']}_{k}_{side}"
                        keys.add(name)
                        scores=file.get_tensor(name).double()
                        pos=x["focus"][side]
                        assert len(scores)==152064 and torch.isfinite(scores).all()
                        assert values["index"]==pos+len(p)-1 and values["focus"]==pos
                        err=max(err,abs(values["lp"][pos]-scores.log_softmax(0)[ans[pos]].item()))
            c=y["conditions"]
            assert len(c["generic"]["prompt"])==len(c["feedback"]["prompt"])
            if c["clean"]["prompt"]==c["feedback"]["prompt"]:
                assert c["clean"]==c["generic"]==c["feedback"]
        assert set(file.keys())==keys
    assert err<1e-4 and positions==done["n_positions"] and len(actual)==n
    if not short:
        pilot=R/job.name.replace("_fit","_smoke")
        assert rows(pilot/"result/measurements.jsonl")==actual[:4]
    info=dict(fit=0,dev=0,forward=n,api=0,steps=0,gradients=0,teacher=TEACHER,positions=positions,
              checks=len(keys),maxerr=err,returned=receipt,bind=sha(job/"payload/bind.json"),
              lock=sha(F/"locked.json"),sha=sha(out/"measurements.jsonl"),seconds=done["elapsed"])
    if not (job/"verified.json").exists():
        dump(job/"verified.json",info)
    assert read(job/"verified.json")==info
    return info


def execute(ctl,op,names):
    assert op=="probe"
    s=ctl.ship
    for name in names:
        phase,idx=re.fullmatch(r"probe_(smoke|fit)([0-9]{2})",name).groups()
        sm=phase=="smoke"
        job=R/name
        if not job.exists():
            package(job,sm)
        b=validate(job)
        assert b["smoke"]==sm
        if not sm:
            pilot=R/("probe_smoke"+idx)
            assert verify(pilot)["forward"]==4
            assert validate(pilot)["lock"]==b["lock"]
        cmd=f"env OPSD_EXPECTED_CARD={UUID} {s.PY} -B -u probe_gpu.py {s.MODEL} {parent}"
        submit(ctl,job,cmd,5400)
        print(name,verify(job),flush=True)
