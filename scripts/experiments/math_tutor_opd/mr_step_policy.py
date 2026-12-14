"""Train causal step decisions on direct first-error labels and cross-fitted teacher probabilities."""
import argparse
import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .benchmark import read, write
from .human_step_features import sha
from .human_step_policy import bundle

ARMS = ("sft", "public", "matched", "shuffled", "fixed", "select", "select_fixed")


def visited(logits, coins, valid):
    """The first sampled stop state is visited. Subsequent states are not."""
    advance = (coins < logits.detach().sigmoid()) & valid
    prior = torch.cat((torch.ones_like(advance[:,:1]), advance[:,:-1].cumprod(1).bool()),1)
    return valid & prior


def objective(logits, raw, labels, valid, teacher, coins, arm):
    counts = valid.sum(1)
    ce_per = F.binary_cross_entropy_with_logits(logits,labels,reduction="none")
    ce = ((ce_per*valid).sum(1)/counts).mean()
    online = visited(logits,coins,valid)
    start = visited(raw,coins,valid)
    active = start if arm in ("fixed","select_fixed") else online
    t = teacher.detach()
    q = t.sigmoid()
    kl_per = q*(F.logsigmoid(t)-F.logsigmoid(logits)) + (1-q)*(F.logsigmoid(-t)-F.logsigmoid(-logits))
    use = active
    if arm in ("select","select_fixed"):
        use = active & (torch.maximum(q,1-q)>=0.8) & ((q-logits.detach().sigmoid()).abs()>=0.2)
    kl = ((kl_per*use).sum(1)/active.sum(1)).mean()
    return ce if arm=="sft" else ce+kl, ce, kl, active, use, online, start


class StepBatch:
    def __init__(self,public,features,labels,teachers):
        self.public=public
        self.case_ids=[r["case"] for r in public]
        assert len(set(self.case_ids))==len(self.case_ids) and set(self.case_ids)==set(labels)==set(teachers)
        raw,hidden,ys=[],[],[]
        targets={k:[] for k in ("public","matched","shuffled")}
        lens=[]
        for r in public:
            key=r["case"];sample=features[key]
            assert set(sample)=={"hidden","raw"} and set(teachers[key])==set(targets)
            y=labels[key];assert r["group"]==y["group"]
            n=len(r["steps"]);first=y["gold_step"]
            assert 0<=first<=n and len(sample["raw"])==n
            expected=[1 if first==0 or j<first else 0 if j==first else None for j in range(1,n+1)]
            assert y["supervision"]==expected
            keep=first or n
            raw.append(sample["raw"][:keep]);hidden.append(sample["hidden"][:keep])
            ys.extend(expected[:keep]);lens.append(keep)
            for mode,values in targets.items():
                z=teachers[key][mode]
                assert len(z)==n and not z.requires_grad and torch.isfinite(z).all()
                values.append(z[:keep])
        self.x=F.normalize(torch.cat(hidden).float(),dim=1)
        self.raw=torch.cat(raw).float()
        self.y=torch.tensor(ys,dtype=torch.float32)
        self.teachers={a:torch.cat(v).float() for a,v in targets.items()}
        self.lens=torch.tensor(lens)
        self.offset=self.lens.cumsum(0)-self.lens
        self.width=self.x.shape[1]
        self.max_steps=max(lens)

    def batch(self, ids, model, arm, all_coins):
        length=self.lens[ids];width=int(length.max())
        col=torch.arange(width)
        valid=col[None,:]<length[:,None]
        flat=(self.offset[ids,None]+col[None,:])[valid]
        raw=torch.zeros(valid.shape,dtype=torch.float32)
        raw[valid]=self.raw[flat]
        logits=raw.masked_scatter(valid,self.raw[flat]+model(self.x[flat]).flatten())
        y=torch.zeros_like(raw);y[valid]=self.y[flat]
        mode=arm if arm in ("public","shuffled") else "matched"
        teacher=torch.zeros_like(raw);teacher[valid]=self.teachers[mode][flat]
        loss,ce,kl,active,use,online,start=objective(logits,raw,y,valid,teacher,all_coins[ids,:width],arm)
        return loss,ce,kl,dict(reached=int(active.sum()),effective_kl=0 if arm=="sft" else int(use.sum()),
                different_paths=int((online!=start).any(1).sum()),known_steps=len(flat))


def first(z,threshold=.5):
    stops=(z.sigmoid()<threshold).nonzero().flatten()
    return int(stops[0])+1 if len(stops) else 0


def fit_arm(data,ids,arm,seed,short):
    head=nn.Linear(data.width,1)
    nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    opt=torch.optim.AdamW(head.parameters(),lr=.015,weight_decay=0)
    records=[];direct=None
    for epoch in range(2 if short else 6):
        gen=torch.Generator().manual_seed(seed+epoch)
        order=ids[torch.randperm(len(ids),generator=gen)]
        coins=torch.rand((len(data.public),data.max_steps),generator=torch.Generator().manual_seed(seed*17+epoch))
        for batch in order.split(64):
            opt.zero_grad(set_to_none=True)
            loss,ce,kl,stat=data.batch(batch,head,arm,coins)
            if short and direct is None and (arm=="sft" or stat["effective_kl"]>0):
                grad=torch.autograd.grad(ce,tuple(head.parameters()),retain_graph=True)
                kg=torch.autograd.grad(kl,tuple(head.parameters()),retain_graph=True)
                direct=dict(ce=float(torch.cat([g.flatten() for g in grad]).norm()),
                            kl_applied=0. if arm=="sft" else float(torch.cat([g.flatten() for g in kg]).norm()))
            loss.backward()
            norm=float(nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True))
            assert norm>0 and torch.isfinite(loss)
            opt.step()
            records.append(dict(epoch=epoch,loss=float(loss.detach()),gradient=norm,**stat))
    change=float(torch.cat([p.detach().flatten() for p in head.parameters()]).norm())
    assert change>0
    if short:
        assert direct and direct["ce"]>0 and (arm=="sft" or direct["kl_applied"]>0)
    return head.eval(),records,dict(updates=len(records),weight_change=change,direct=direct,
        known=sum(r["known_steps"] for r in records),reached=sum(r["reached"] for r in records),
        effective_kl=sum(r["effective_kl"] for r in records),different_paths=sum(r["different_paths"] for r in records))


def main(args):
    torch.set_num_threads(3)
    args.out.mkdir(exist_ok=False,parents=True)
    public,features,receipt=bundle(args.features,args.pack/"public.json")
    labels={r["case"]:r for r in read(args.pack/"labels.json")}
    teacher_receipt=read(args.teachers/"receipt.json")
    assert not teacher_receipt["short"] and teacher_receipt["n"]==len(public)
    assert teacher_receipt["bound"]["features"]==receipt["feature_sha256"]
    assert teacher_receipt["bound"]["labels"]==sha(args.pack/"labels.json")
    ts=sha(args.teachers/"oof_logits.pt")
    assert ts==teacher_receipt["teacher_cache"]
    teachers=torch.load(args.teachers/"oof_logits.pt",weights_only=True,map_location="cpu")
    data=StepBatch(public,features,labels,teachers)
    bound=dict(public=sha(args.pack/"public.json"),labels=sha(args.pack/"labels.json"),features=receipt["feature_sha256"],
               teacher_sha=ts,teacher_model_sha=receipt["teacher_sha256"],code=sha(Path(__file__)),seed=args.seed)
    ids=torch.arange(len(public));held=[]
    if args.short:
        ids=ids[:64]
        train_groups={public[j]["group"] for j in ids.tolist()}
        for need in (True,False):
            fresh=[j for j,r in enumerate(public) if r["group"] not in train_groups and
                   (labels[r["case"]]["gold_step"]>0)==need]
            for j in fresh:
                if public[j]["group"] in train_groups:continue
                held.append(j);train_groups.add(public[j]["group"])
                if len(held)==(4 if need else 8):break
        assert len(held)==8
    else:
        short=read(args.short_receipt)
        assert short["short"] and short["bound"]==bound and len(short["short_readout"])==8
    results,weights={},{}
    output={public[j]["case"]:{"gold":labels[public[j]["case"]]["gold_step"],
                                "raw":first(features[public[j]["case"]]["raw"])} for j in held}
    for arm in ARMS:
        model,records,info=fit_arm(data,ids,arm,args.seed,args.short)
        path=args.out/(arm+".pt")
        torch.save(model.state_dict(),path)
        weights[arm]=sha(path);results[arm]=info
        write(args.out/(arm+"_updates.json"),records)
        for j in held:
            k=public[j]["case"];row=features[k]
            with torch.no_grad():
                output[k][arm]=first(row["raw"]+model(F.normalize(row["hidden"].float(),dim=1)).flatten())
    assert ts==sha(args.teachers/"oof_logits.pt")
    write(args.out/"receipt.json",dict(bound=bound,short=args.short,fit_rows=len(ids),width=data.width,arms=results,
                                      weights=weights,short_readout=output,teacher_unchanged=True))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("features","pack","teachers","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--short",action="store_true")
    p.add_argument("--short-receipt",type=Path)
    p.add_argument("--seed",type=int,required=True)
    main(p.parse_args())
