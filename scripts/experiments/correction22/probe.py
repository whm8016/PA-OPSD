"""Four-way no-update forward pass. Re-read raw decision logits independently."""
import math,sys,shutil,re,json
from . import BASE,R,P,SRC,PORT,UUID,read,rows,lines,dump,sha,hidden
from .panel import with_note,GENERIC,common,bind,get_plan
from .launch import run
from ..expert21 import prompt

def inputs(smoke):
    z=rows(R/"probe.jsonl")
    if smoke:z=[z[i] for i in (0,4,44,125)]
    for x in z:
        if x["accepted"]:
            x["generic"]=with_note(x["teacher"],GENERIC)
            x["feedback"]=with_note(x["teacher"],x["reason"])
    return z

def package(job,smoke):
    p=common(job)
    boot=(P/"gpu.py").read_text("utf8").split("@torch.inference_mode()")[0]
    assert "start = time.time()" in boot and "import learn" not in boot
    (p/"boot.py").write_bytes(boot.encode())
    shutil.copyfile(SRC/"probe_gpu.py",p/"gpu.py")
    lines(p/"probe.jsonl",inputs(smoke))
    return bind(p,arm="probe",smoke=smoke,uuid=UUID)

def verify(job):
    import numpy as np
    from safetensors import safe_open
    import torch
    torch.set_num_threads(1)
    cfg=read(job/"payload/bind.json");sm=cfg["smoke"]
    assert cfg["sha"]["gpu.py"]==sha(SRC/"probe_gpu.py")
    data=inputs(sm)
    assert rows(job/"payload/probe.jsonl")==data
    v=job/"result";done=read(v/"done.json")
    assert done["teacher"]==BASE and done["steps"]==done["gradients"]==0 and done["n"]==len(data)
    results=rows(v/"probabilities.jsonl")
    checks=[];mx=0;seen=set()
    with safe_open(v/"decisions.safetensors",framework="pt",device="cpu") as f:
        for x,y in zip(data,results,strict=True):
            assert (x["i"],x["id"])==(y["i"],y["id"])
            assert y["prompts"]=={k:prompt(x[k]) for k in ["public","teacher","generic","feedback"] if k in x}
            assert math.isfinite(y["anchor_kl"]) and y["anchor_kl"]>-1e-5
            for e,g in zip(x["eligible"],y["positions"],strict=True):
                k,a,b=e["k"],e["a"][0],e["b"][0]
                assert (k,a,b,e["name"])==(g["k"],g["a"],g["b"],g["name"])
                assert set(g["conditions"])==set(y["prompts"])=={"public","teacher","generic","feedback"}
                row=dict(i=x["i"],qid=x["question"],kind=x["kind"],test=g["name"],k=k,old=b,new=a)
                for key in ["public","teacher","generic","feedback"]:
                    c=g["conditions"][key]
                    name=f'{x["i"]}_{e["name"]}_{key}'
                    seen.add(name)
                    z=f.get_tensor(name).double()
                    assert z.numel()==done["vocab"] and torch.isfinite(z).all()
                    assert c["index"]==len(y["prompts"][key])+k-1 and abs(c["l2sum"]-1)<1e-4
                    q=z.softmax(0)
                    if key=="public":
                        p=q
                        ce=p.clone()
                        ce[a]-=1
                    kd=p-q
                    for value,expected in [(c["new"],q[a].log()),(c["old"],q[b].log()),(c["delta"],z[a]-z[b]),
                           (c["ce"],ce.norm()),(c["kl"],kd.norm()),(c["mix"],((ce+kd)/2).norm()),
                           (c["template_agreement"],ce@kd),(c["dot_new"],kd[a]),(c["dot_old"],kd[b])]:
                        err=abs(value-expected.item())
                        assert err<1e-4,err
                        mx=max(mx,err)
                    row[key]=c["delta"]
                    row[key+"_ce_dot"]=c["template_agreement"]
                    row[key+"_new"]=c["new"]
                    row[key+"_old"]=c["old"]
                    if e["name"]=="action":
                        assert len(c["a"])==len(e["a"]) and len(c["b"])==len(e["b"])
                        row[key+"_step"]=float(np.mean(c["a"])-np.mean(c["b"]))
                row["shift"]=row["feedback"]-row["teacher"]
                row["vs_generic"]=row["feedback"]-row["generic"]
                checks.append(row)
        assert seen==set(f.keys())
    assert len(checks)==(5 if sm else 42)
    lines(job/"pairs.jsonl",checks)
    fields={}
    for label in ("action","local"):
        part=[w for w in checks if w["test"]==label]
        fields[label]=dict(n=len(part),wins=sum(w["shift"]>0 for w in part),losses=sum(w["shift"]<0 for w in part),
            mean=float(np.mean([w["shift"] for w in part])),vs_generic=float(np.mean([w["vs_generic"] for w in part])))
    result=dict(fit=0,forward=len(data),dev=0,api=0,steps=0,pairs=sha(job/"pairs.jsonl"),
        max_error=mx,forward_logits=len(seen),conditions=fields,arm="probe",parent=BASE,bind=sha(job/"payload/bind.json"))
    dump(job/"verified.json",result)
    print(result)

def main(name):
    assert re.fullmatch("probe_(smoke|fit)[0-9]+",name)
    sm="smoke" in name
    job=R/name
    get_plan()
    cfg=package(job,sm) if not job.exists() else read(job/"payload/bind.json")
    assert cfg["smoke"]==sm and cfg["arm"]=="probe"
    if not sm:
        prior=R/name.replace("_fit","_smoke")
        assert read(prior/"verified.json")["forward"]==4
        prev=read(prior/"payload/bind.json")
        assert prev["uuid"]==cfg["uuid"] and prev["plan"]==cfg["plan"]
        assert all(prev["sha"][k]==cfg["sha"][k] for k in ("gpu.py","code.zip","boot.py"))
    run(job,3600)
    verify(job)
if __name__=="__main__":
    hidden()
    for tag in sys.argv[1:]:main(tag)
