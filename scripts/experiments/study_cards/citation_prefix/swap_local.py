"""One CPU optimizer step. Architecture check only. No new 7B generations."""
import os
import sys
import json
from pathlib import Path
os.environ["HF_HUB_OFFLINE"]="1"
import torch
from .local import make, warm, op, params, read, load, sha, TOK, AutoTokenizer
from .run import bridge, tr, branch, append
from .paired_swap import swap
from .trace import digits


def dist(x,y):
    return sum((x[k].double()-y[k].double()).square().sum().item() for k in x)**.5


def local(z,ref,d,n):
    z.retain_grad()
    coefficient=.005/n
    l=branch.local_objective(z,ref,d,"evidence")
    expected=torch.zeros_like(z,dtype=torch.float64)
    pos,neg=d["pos"],d["neg"]
    v=z.detach().double()
    m=v[neg].exp().sum()/v[pos+neg].exp().sum()
    expected[pos]=-coefficient*m*v[pos].softmax(-1)
    expected[neg]=coefficient*m*v[neg].softmax(-1)
    return l*coefficient,expected


def run(p,audit,out):
    assert __debug__
    out.mkdir()
    torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(TOK.parent,local_files_only=True)
    table=digits(lambda s:tok.encode(s,add_special_tokens=False))
    batch=read(p/"local01/evidence/rollouts.jsonl")
    cards=read(p/"package01/inputs/sft420.jsonl")[:4]
    labels=read(p/"prepare02/choices.jsonl")[:4]
    checks=read(audit/"evidence.jsonl")[:4]
    actual=read(p/"evidence/rollouts.jsonl")[:4]
    n=len(batch)
    assert n==4 and sum(map(lambda x:len(x["tokens"]),batch))==666
    parent=p/"local01/parent"
    source=load(p/"local01/summary.json")
    assert sha(parent/"adapter_model.safetensors")==source["parent"]
    report=dict(parent=source["parent"],code=sha(Path(__file__)),source=sha(audit/"summary.json"),
                ids=[z["id"] for z in batch],tokens=666,lr=5e-5,steps=1,seed=42,weights=[.5,.49,.005,.005])
    afters=[]
    gradients=[]
    for mode in ("repeat","swap"):
        model=make()
        warm.initialize(model,parent)
        before=params(model)
        frozen={k:v.detach().clone() for k,v in model.named_parameters() if not v.requires_grad}
        assert len(before)==56 and all(torch.equal(v,frozen[k.replace(".default.",".snapshot.")]) for k,v in before.items())
        ps=[p for p in model.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(ps,lr=5e-5,weight_decay=0.)
        opt.zero_grad(set_to_none=True)
        folder=out/mode
        folder.mkdir()
        probes=[]
        for u,r,c,check,real in zip(batch,cards,labels,checks,actual,strict=True):
            assert all(u[k]==real[k] for k in ("prompt","teacher","tokens","gold","id"))
            assert u["id"]==r["id"]==c["id"] and op.ids(tok,r["public"])==u["prompt"]
            seq=u["tokens"]
            model.train()
            z=op.logits(model,u["prompt"],u["gold"])
            ce=.5*torch.nn.functional.cross_entropy(z.float(),torch.tensor(u["gold"]))
            assert abs(ce.item()-u["ce"])<2e-6
            (ce/n).backward()
            del z
            ref=tr.frozen(model,u["teacher"],seq)
            model.train()
            y=op.logits(model,u["prompt"],seq)
            assert y.requires_grad and not ref.requires_grad and len(y)==len(seq)
            kl=bridge.loss_fn(y,ref,"forward")
            assert abs(kl.item()-u["kl"])<2e-6
            d=u["decision"]
            assert bool(d)==check["active"]
            meta=dict(id=u["id"],ce=ce.item(),kl=kl.item(),active=bool(d))
            if not d:
                (.50*kl/n).backward()
            else:
                k=d["k"]
                assert k==17 and check["prefix"]==seq[:k]
                slot=branch.locate(seq[:k]+[0],tok.decode,table,c["choices"])
                assert all(v==d[key] for key,v in slot.items())
                new,indices=swap(r["public"],c["choices"],slot,table)
                assert op.ids(tok,new)==check["new_prompt"]
                other=check["new_prompt"] if mode=="swap" else u["prompt"]
                assert len(other)==len(u["prompt"])
                first=y[k]
                second=op.logits(model,other+seq[:k],[tok.eos_token_id])[0]
                assert second.requires_grad and (mode=="swap" or torch.allclose(first,second,atol=2e-6))
                with torch.no_grad():
                    assert torch.allclose(second,op.logits(model,other,seq)[k],atol=2e-6)
                a,da=local(first,ref[k],slot,n)
                b,db=local(second,ref[k],slot,n)
                if mode=="repeat":
                    assert abs((a+b).item()*n+.49*kl.item()+ce.item()-u["loss"])<3e-6
                (.49*kl/n+a+b).backward()
                for z,g in ((first,da),(second,db)):
                    assert torch.allclose(z.grad.double(),g,atol=1e-9,rtol=1e-5)
                ix=slot["pos"]+slot["neg"]
                meta.update(k=k,indices=indices,view_prompt=other,common_prefix=seq[:k],token_ids=ix,
                            gradients=[z.grad[ix].tolist() for z in (first,second)],
                            raw_loss=[t.item()*n/.005 for t in (a,b)])
                probes.append((u["teacher"],seq,ref.clone(),u["prompt"],y[k].detach().clone(),k))
                del first,second,a,b
            append(folder/"rollouts.jsonl",meta)
            del y,ref,kl,ce
        gradients.append({k:v.grad.clone() for k,v in model.named_parameters() if v.requires_grad})
        norm=torch.nn.utils.clip_grad_norm_(ps,1,error_if_nonfinite=True).item()
        opt.step()
        assert norm>0 and all(opt.state[v]["step"].item()==1 for v in ps)
        after=params(model)
        afters.append(after)
        for k,v in model.named_parameters():
            if k in frozen:
                assert v.grad is None and torch.equal(v,frozen[k]) and not v.requires_grad
        assert len(probes)==1
        t,s,old,prompt,row,k=probes[0]
        with torch.no_grad():
            assert torch.equal(old,tr.frozen(model,t,s))
            model.train()
            change=(op.logits(model,prompt,s)[k]-row).norm().item()
        assert change>0 and dist(before,after)>0
        model.save_pretrained(folder/"adapter",selected_adapters=["default"],save_embedding_layers=False)
        report[mode]=dict(l2=dist(before,after),norm=norm,changed=sum(not torch.equal(before[k],after[k]) for k in after),
                          frozen=len(frozen),logits_delta=change,adapter=sha(folder/"adapter/adapter_model.safetensors"))
        print(mode,report[mode],flush=True)
    report.update(gradient_l2=dist(*gradients),between_l2=dist(*afters))
    assert report["gradient_l2"]>0 and report["between_l2"]>0
    (out/"summary.json").write_text(json.dumps(report,indent=2),"utf8")
    print("passed",report["gradient_l2"],report["between_l2"])


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
