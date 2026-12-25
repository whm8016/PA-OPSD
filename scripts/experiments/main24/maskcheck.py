"""One disposable update on archived real texts to exercise both branches on the GPU.

This test is explicitly off-policy. It never serves as a gate in place of the ordinary
online short batch and the resulting adapter is never sent to a formal job.
"""
from pathlib import Path
import json
import os
import re
import subprocess
import sys

from . import R, OLD, TEACHER, START, desk, dump, hidden, now, read, rows, sha, verify_plan
from .feedback import F, checked
from . import execute


def cases():
    lock=checked()
    archived=rows(OLD/"result/rollouts.jsonl")
    marked=rows(F/"review.jsonl")
    first={}
    for i,item in enumerate(marked):
        m=item["markers"]
        kind="fallback" if len(m)==0 else "two" if len(m)==2 else "math" if m[0]["kind"]=="数学" else "history"
        first.setdefault(kind,i+1)
    assert first==dict(fallback=1,history=2,two=3,math=14)
    samples=[]
    for role,i in first.items():
        raw,y=archived[i-1],marked[i-1]
        assert y["id"]==raw["id"]
        z=y["markers"]
        a,b=(z[0]["start"],z[0]["end"]) if z else (0,len(raw["tokens"]))
        samples.append(dict(i=i,role=role,id=y["id"],source=lock["source"],tokens=raw["tokens"],
                            expected=[a,b],title=z[0]["kind"] if z else None))
    return samples


TAIL='''
from original import bridge
from recorded import selected
assert cfg["smoke"] and cfg["key"]=="local" and len(selected)==4
data=read("fit")
examples=[data[z["i"]-1] for z in selected]
assert [x["id"] for x in examples]==[z["id"] for z in selected]
def recorded_sample(model, tokenizer, prompts, limit, fixed):
    assert model is net and tokenizer is tok and not fixed and limit==192
    assert prompts==[tr.op.ids(tok,x["public"]) for x in examples]
    return [z["tokens"] for z in selected]

start=time.time()
audit(True)
opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
native=bridge.sample
try:
    bridge.sample=recorded_sample
    torch.manual_seed(42)
    learn.step(net,tok,examples,"uniform",opt,params,out,1)
finally:
    bridge.sample=native
assert all(opt.state[p]["step"].item()==1 for p in params)
norms=audit(False)
warm.audit(net,teacher,initial=False)
net.eval()
net.save_pretrained(out/"adapter",selected_adapters=["default"])
saved=warm.weights(out/"adapter")
for name,p in net.named_parameters():
    if p.requires_grad:
        assert torch.equal(p.detach().cpu(),saved[name.replace(".default.",".")])
with torch.no_grad():
    p=tr.op.ids(tok,examples[-1]["public"])
    seq=selected[-1]["tokens"]
    before=tr.op.logits(net,p,seq)
    net.load_adapter(out/"adapter",adapter_name="test")
    net.set_adapter("test")
    net.eval()
    assert torch.equal(before,tr.op.logits(net,p,seq))
meta=dict(technical=True,archived=True,on_policy=False,deploy=False,params=len(params),steps=1,
    teacher=warm.validate(teacher),parent=sha(student/"adapter_model.safetensors"),reload=True,
    student=sha(out/"adapter/adapter_model.safetensors"),norms=norms,peak=torch.cuda.max_memory_allocated(),
    seconds=time.time()-start,api=0)
(out/"done.json").write_text(json.dumps(meta,allow_nan=False))
print("technical replay only",meta["seconds"],flush=True)
'''


def instrument(job,b,files):
    assert re.fullmatch(r"masktrace\d\d",job.name) and b["smoke"] and b["key"]=="local"
    first='start=time.time()\naudit(True)'
    assert files["gpu.py"].count(first)==1
    return dict(files, **{"gpu.py":files["gpu.py"].split(first)[0]+TAIL,
                          "recorded.py":"selected="+repr(cases())+"\n"})


def verify(job):
    from .verify import check_updates, encode, ids, tokenizer
    from .window import locate
    import math
    cfg=desk.verify_local(job)
    assert cfg["smoke"] and cfg["key"]=="local" and cfg["train"]
    assert re.fullmatch(r"masktrace\d\d",job.name)
    b=execute.validate_inputs(job)
    assert b["teacher"]==TEACHER and b["start"]==START
    src=rows(job/"payload/fit.jsonl")
    out=job/"result"
    done=read(out/"done.json")
    assert done["technical"] and done["archived"] and not done["on_policy"] and not done["deploy"]
    assert done["reload"] and done["parent"]==START and done["teacher"]==TEACHER
    assert done["steps"]==1 and done["params"]==392 and done["api"]==0
    movement=check_updates(job,done)
    steps=rows(out/"steps.jsonl")
    assert len(steps)==1 and steps[0]["updated"] and steps[0]["base_equal"] and steps[0]["grad"]>0
    assert read(out/"step1.json")["numel"]==20185088
    results=[]
    for item,r in zip(cases(),rows(out/"rollouts.jsonl"),strict=True):
        x=src[item["i"]-1]
        assert x["id"]==r["id"]==item["id"] and r["tokens"]==item["tokens"]
        assert r["prompt"]==encode(x["public"]) and r["teacher"]==encode(x["teacher"])
        assert r["gold"]==ids(x["content"])+[151645]
        assert r["input_shift_verified"] and r["offsets"]==[len(r["prompt"])-1,len(r["teacher"])-1]
        hit=locate(x,r["tokens"],tokenizer())
        assert hit==r["match"] and (hit["kind"] if hit else None)==item["title"]
        assert r["kl_range"]==item["expected"]
        a,e=r["kl_range"]
        ce,kl=r["ce_gradient"],r["kl_gradient"]
        assert len(ce)==len(r["gold"]) and len(kl)==len(r["tokens"])
        assert all(math.isfinite(t) and t>0 for t in ce+kl[a:e])
        assert not any(kl[:a]+kl[e:])
        assert abs(r["weight"]-.5)<=2**-24 and max(r["kl_error"],r["ce_error"]) < .012
        results.append(dict(i=item["i"],kind=item["role"],positions=[a,e],kl=e-a,
            outside=len(kl)-(e-a),nonzero_outside=0,ce=len(ce),kl_error=r["kl_error"]))
    assert len(results)==4
    report=dict(technical=True,archived=True,on_policy=False,dev=0,formal=0,api=0,steps=1,
                movement=movement,teacher_frozen=True,student_disposable=done["student"],samples=results,
                binding=sha(job/"bind.json"),source=sha(OLD/"result/rollouts.jsonl"),return_sha=sha(job/"returned.json"))
    if not (job/"verified.json").exists():
        dump(job/"verified.json",report)
    assert read(job/"verified.json")==report
    return report


def run(name):
    hidden()
    verify_plan()
    assert read(R/"deskprobe_fit51/verified.json")["forward"]==128
    assert read(R/"deskequal_smoke61/verified.json")["steps"]==1
    job=R/name
    assert not job.exists()
    execute.package(job,"local",True)
    dump(job/"technical_only.json",dict(selection=cases(),api=0,disposable=True,source=sha(__file__)))
    with desk.available(job/"wait.log") as card:
        cfg=desk.stage(job,"local",card)
        assert "recorded.py" in cfg["local_code"]
        desk.launch(job)
    print(verify(job),flush=True)


if __name__=="__main__":
    _,mode,name=sys.argv
    assert re.fullmatch(r"masktrace\d\d",name)
    if mode=="start":
        log=R/(name+".log")
        with log.open("xb") as fp:
            p=subprocess.Popen([sys.executable,"-B","-u","-X","utf8","-m",__spec__.name,"run",name],
                creationflags=subprocess.CREATE_NO_WINDOW,stdout=fp,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                env=dict(os.environ,PYTHONUTF8="1",PYTHONHASHSEED="0",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
        dump(log.with_suffix(".start.json"),dict(pid=p.pid,at=now(),entry=sha(__file__),job=name))
        print(name,p.pid)
    else:
        assert mode=="run"
        run(name)
