"""Replay detached logits of a fixed teacher. No parameter gradients or updates."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
from zipfile import ZipFile
import torch
from pressure import readout


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert __debug__ and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    cfg=json.loads(Path("bind.json").read_text("utf-8"))
    assert all(digest(k)==v for k,v in cfg["sha"].items())
    assert cfg["stage"]=="probe" and cfg["steps"]==0
    with ZipFile("code.zip") as z:
        assert all(".." not in n and not n.startswith("/") and n.endswith(".py") for n in z.namelist())
        z.extractall()
    from transformers import AutoTokenizer
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.study_cards.plan_a import train as tr
    from scripts.experiments.study_cards.plan_a import warm
    model,parent=map(Path,sys.argv[1:])
    assert warm.validate(parent)==cfg["parent"]
    assert torch.cuda.is_bf16_supported()
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    net=tr.op.baseline.new_student(model)
    reduce_mlp_peak(net,training_only=True)
    warm.initialize(net,parent)
    for m in net.modules():
        if isinstance(m,torch.nn.Dropout):
            m.p=0
    warm.audit(net,parent,initial=True)
    assert sum(p.requires_grad for p in net.parameters())==392
    net.eval()
    data=[json.loads(x) for x in Path("probes.jsonl").read_text("utf8").splitlines()]
    assert len(data)==128
    data=data[:4] if cfg["smoke"] else data
    first=data[0]
    out=Path("result")
    out.mkdir()
    n_forward=0
    n_checks=0
    start=time.time()
    with torch.no_grad():
        net.requires_grad_(False)
        ref=tr.op.logits(net,first["prompts"]["public"],first["seq"]).cpu()
        net.set_adapter("snapshot")
        net.requires_grad_(False)
        net.eval()
        assert not any(p.requires_grad for p in net.parameters())
        for j,x in enumerate(data):
            assert x["index"]==j and list(x["prompts"])==cfg["arms"]
            seq=x["seq"]
            loc=x["locations"]
            target=[seq[k] for k in loc]
            scores={}
            cache={}
            student=None
            for tag,p in x["prompts"].items():
                key=tuple(p)
                if key in cache:
                    scores[tag]={"source":cache[key]}
                    continue
                cache[key]=tag
                assert max(p)<len(tok) and 0<len(seq)<=192 and len(p)+len(seq)<=32768
                z=tr.op.logits(net,p,seq)
                n_forward+=1
                assert not z.requires_grad and z.shape==(len(seq),152064)
                if tag=="public":
                    if j==0:
                        assert torch.equal(ref,z.cpu())
                        # Changing the last input continuation must not affect earlier logits.
                        changed=seq[:]
                        changed[-2]=seq[0] if seq[-2]!=seq[0] else seq[-2]+1
                        other=tr.op.logits(net,p,changed)
                        assert torch.equal(z[:-1],other[:-1]) and not torch.equal(z[-1],other[-1])
                        del other
                    student=z[loc].detach().clone() if loc else None
                sample=z.float().log_softmax(-1).gather(-1,torch.tensor(seq,device=z.device)[:,None]).flatten()
                s=dict(source=tag,mean_log=sample.mean().item(),logp=sample.tolist())
                if loc:
                    s["position"]=readout(student,z[loc].detach(),target,independent=j<4)
                    n_checks+=int(j<4)
                scores[tag]=s
                del z
            tr.append(out/"scores.jsonl",dict(id=x["id"],index=j,locations=loc,target=target,values=scores))
            if j<4 or (j+1)%8==0:
                print(j+1,len(data),n_forward,round(time.time()-start,1),flush=True)
        assert torch.equal(ref,tr.op.logits(net,first["prompts"]["public"],first["seq"]).cpu())
        net.set_adapter("default")
        net.eval()
        assert torch.equal(ref,tr.op.logits(net,first["prompts"]["public"],first["seq"]).cpu())
    warm.audit(net,parent,initial=True)
    assert all(p.grad is None for p in net.parameters())
    done=dict(n=len(data),bind=digest("bind.json"),scores=digest(out/"scores.jsonl"),parent=warm.validate(parent),
              steps=0,model_backward=0,api=0,detached_checks=n_checks,forwards=n_forward+4,teacher_unchanged=True,
              same_logits=True,causality=True,seconds=time.time()-start,seed=42,torch=torch.__version__,
              gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated())
    (out/"done.json").write_text(json.dumps(done,allow_nan=False),"utf8")
    print(done,flush=True)


if __name__=="__main__":
    main()
