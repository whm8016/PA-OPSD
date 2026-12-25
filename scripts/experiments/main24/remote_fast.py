"""Frozen experience screen on the actual 4090 D equal-weight student. No network evaluation."""
import re
import shutil

from . import HERE, R, OLD, TEACHER, START, dump, lines, read, rows, sha
from . import fast, probe, execute, rejoin
from .verify import returned, verify as verified_student
from ..tutor_harness20.design import encode,tokenizer


def origin():
    matches=[x for x in R.glob("equal_fit0[2-9]") if (x/"verified.json").exists()]
    assert len(matches)==1
    home=matches[0]
    v=verified_student(home)
    assert v["n"]==128 and v["dev"]==140 and v["steps"]==32 and v["key"]=="equal"
    assert v["device"]==rejoin.GPU and v["start"]==START and v["teacher"]==TEACHER
    assert v["opening_multiplier"]==1 and v["first_replayed"]
    path=home/"result/adapter"
    assert sha(path/"adapter_model.safetensors")==v["student"]
    return dict(model=path.relative_to(R).as_posix(),weights=v["student"],
                config=sha(path/"adapter_config.json"),source=sha(home/"verified.json"))


def worker():
    # Only adapt imports and the local parent path. Preserve the three generation loops.
    src=(HERE/"fast_gpu.py").read_text("utf8")
    before='from boot import tr, warm, parent, start, net, tok, params, read, out, cfg, root, time, json, torch, peft, sha'
    after='''from boot import tr, warm, parent, start, net, tok, params, read, out, cfg, time, json, torch
import peft, os, hashlib, re
from pathlib import Path
root=Path.cwd().parent.resolve()
assert root.name=="adaptive_main24_20261221_r1"
assert re.fullmatch(r"equal_fit0[2-9]/result/adapter",cfg["model"])
assert os.environ["OPSD_EXPECTED_CARD"]==cfg["uuid"]
assert os.environ["PYTHONHASHSEED"]=="0" and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
'''
    check='assert source.resolve().is_relative_to(root/"outputs/pa_opsd/main24_20261221_r1")'
    assert src.count(before)==src.count(check)==1
    src=src.replace(before,after).replace(check,'assert source.resolve()==source and source.is_dir()')
    compile(src,"worker.py","exec")
    return src


def recipe(smoke):
    locked=read(fast.LOCKED/"locked.json")
    assert locked["code"]==sha(HERE/"fast.py") and not locked["api"]
    return dict(key="fast",train=False,smoke=smoke,parent=TEACHER,**origin(),seed=42,
                uuid=rejoin.GPU,lock=sha(fast.LOCKED/"locked.json"),plan=sha(R/"plan.json"),
                generator=sha(HERE/"fast_gpu.py"),api=0)


def prepare(job,smoke):
    b=recipe(smoke)
    p=job/"payload"
    p.mkdir(parents=True)
    for name in ("code.zip","boot.py"):
        assert sha(probe.SRC/name)==probe.CODE[name]
        shutil.copyfile(probe.SRC/name,p/name)
    assert sha(p/"code.zip")==sha(OLD/"payload/code.zip")
    (p/"worker.py").write_text(worker(),encoding="utf8",newline="\n")
    lines(p/"inputs.jsonl",fast.inputs(smoke))
    dump(p/"bind.json",dict(b,sha={f.name:sha(f) for f in sorted(p.iterdir())}))


def verify_input(job):
    assert re.fullmatch(r"fast_(smoke|fit)0[2-9]",job.name)
    p=job/"payload"
    b=read(p/"bind.json")
    smoke="_smoke" in job.name
    assert set(b["sha"])=={"boot.py","code.zip","inputs.jsonl","worker.py"}
    assert all(sha(p/name)==h for name,h in b["sha"].items())
    assert all(sha(p/name)==probe.CODE[name] for name in ("boot.py","code.zip"))
    assert (p/"worker.py").read_bytes()==worker().encode("utf8")
    assert rows(p/"inputs.jsonl")==fast.inputs(smoke)
    assert b==dict(recipe(smoke),sha=b["sha"])
    return b


def schedule(data):
    for active in [True,False]:
        group=[v for v in data if v["active"]==active]
        for offset in range(0,len(group),4):
            batch=group[offset:offset+4]
            for key in fast.ORDER if active else ["public"]:
                for v in batch:
                    yield key,v


def verify(job):
    b=verify_input(job)
    ret=returned(job)
    out=job/"result"
    data=fast.inputs(b["smoke"])
    n=len(data)
    active=sum(x["active"] for x in data)
    assert (n,active)==((4,3) if b["smoke"] else (128,87))
    meta=read(out/"done.json")
    assert meta["model"]==b["weights"] and meta["unchanged"] and meta["deterministic"]
    assert meta["steps"]==meta["gradients"]==0 and meta["n"]==n
    assert not (out/"adapter").exists()
    actual=rows(out/"generated.jsonl")
    assert len(actual)==meta["actual"]==n+2*active
    seen={}
    for (arm,x),v in zip(schedule(data),actual,strict=True):
        i=x["i"]
        assert v["arm"]==arm and (i,arm) not in seen
        assert v["id"]==x["id"] and i==v["i"] and v["active"]==x["active"]
        assert v["prompt"]==encode(x["prompts"][arm])
        seq=v["tokens"]
        assert len(seq)<=192 and not set(seq[:-1]) & {151643,151645}
        assert not seq or len(seq)==192 or seq[-1] in (151643,151645)
        assert tokenizer().decode(seq,skip_special_tokens=True)==v["content"]
        seen[i,arm]={k:z for k,z in v.items() if k!="arm"}
    checks={}
    for arm in fast.ORDER:
        path=out/(arm+".jsonl")
        answers=rows(path)
        for x,v in zip(data,answers,strict=True):
            assert seen[x["i"],arm if x["active"] else "public"]==v
            assert v["prompt"]==encode(x["prompts"][arm])
            diff=len(v["prompt"])-len(seen[x["i"],"public"]["prompt"])
            assert diff==(56 if arm!="public" and x["active"] else 0)
        checks[arm]=dict(n=len(answers),sha=sha(path),empty=sum(not x["content"].strip() for x in answers),
                         cap=sum(len(x["tokens"])==192 for x in answers))
    result=dict(model=b["weights"],n=n,active=active,generated=len(actual),reuse=2*(n-active),
                checks=checks,gradients=0,steps=0,api=0,fit=0,dev=0,lock=b["lock"],uid=b["uuid"],
                returned=ret,binding=sha(job/"payload/bind.json"),source=b["source"])
    if not (job/"verified.json").exists():
        dump(job/"verified.json",result)
    assert result==read(job/"verified.json")
    return result


def run(ctl,name):
    job=R/name
    assert re.fullmatch(r"fast_(smoke|fit)0[2-9]",name)
    smoke="_smoke" in name
    if not job.exists():
        prepare(job,smoke)
    b=verify_input(job)
    if not smoke:
        short=R/name.replace("_fit","_smoke")
        assert verify(short)["steps"]==0
        pilot=read(short/"payload/bind.json")
        assert {k:v for k,v in b.items() if k!="sha"}==dict(
            {k:v for k,v in pilot.items() if k!="sha"},smoke=False)
        for key in ("boot.py","code.zip","worker.py"):
            assert pilot["sha"][key]==b["sha"][key]
    s=ctl.ship
    command=f"env OPSD_EXPECTED_CARD={rejoin.GPU} {s.PY} -B -u worker.py {s.MODEL} {execute.parent}"
    execute.submit(ctl,job,command,7200)
    print("verified",name,verify(job),flush=True)
