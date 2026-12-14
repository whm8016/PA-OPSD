"""Train a sequential stop/continue policy on human-rated reasoning steps."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .benchmark import read, write
from .human_step_features import sha


ARMS = ("sft","public_opd","matched_opd","shuffled_opd","cached_matched")


def visits(continue_logits, uniform):
    """Include the state taking the first stop action. Never visit later states."""
    stops=(uniform >= continue_logits.detach().sigmoid()).nonzero().flatten()
    return int(stops[0])+1 if len(stops) else len(uniform)


def first_error(continue_logits):
    stops=(continue_logits < 0).nonzero().flatten()
    return int(stops[0])+1 if len(stops) else 0


def bernoulli_kl(student, teacher):
    q=teacher.detach().sigmoid()
    return (q*(F.logsigmoid(teacher.detach())-F.logsigmoid(student))
            +(1-q)*(F.logsigmoid(-teacher.detach())-F.logsigmoid(-student))).mean()


def supervised(logits, labels):
    loss=F.binary_cross_entropy_with_logits(logits,labels,reduction="none")
    return loss[-1]+.25*loss[:-1].mean() if len(loss)>1 else loss[-1]


def logits_for(head, row):
    features=F.normalize(row["hidden"].float(),dim=-1)
    return row["raw"]+head(features).flatten()


def bundle(folder,public):
    receipt=read(folder/"complete.json")
    assert receipt["public_sha256"]==sha(public) and receipt["feature_sha256"]==sha(folder/"features.pt")
    result=torch.load(folder/"features.pt",map_location="cpu",weights_only=True)
    cases=read(public)
    assert {r["case"] for r in cases}==set(result) and len(cases)==len(result)
    for r in cases:
        item=result[r["case"]]
        assert len(item["raw"])==len(item["hidden"])==len(r["steps"])
        assert all(torch.isfinite(x).all() and not x.requires_grad for x in item.values())
    return cases,result,receipt


def train(args):
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=False)
    rows,cache,receipt=bundle(args.features,args.public)
    assert receipt.get("donors") and all(set(v)=={"raw","hidden","matched","shuffled"} for v in cache.values())
    labeled=read(args.labels)
    labels={x["case"]:x for x in labeled}
    assert len(labels)==len(labeled)==len(rows) and set(labels)==set(cache)
    for r in rows:
        lab=labels[r["case"]]
        assert r["group"]==lab["group"] and lab["gold"] in (0,len(r["steps"]))
        assert lab["step_labels"] in ([1]*len(r["steps"]),[1]*(len(r["steps"])-1)+[-1],
                                      [1]*(len(r["steps"])-1)+[0])
        assert (lab["step_labels"][-1]==1)==(lab["gold"]==0)
    if args.short:
        pairs={}
        for r in rows:
            k=(r["group"],labels[r["case"]]["pair"])
            pairs.setdefault(k,[]).append(r)
        available=[p for p in pairs.values() if len(p)==2 and len(p[0]["steps"])>1]
        assert len(available)>=2
        rows=available[0]+next(p for p in available[1:] if p[0]["group"]!=available[0][0]["group"])
        train_groups={r["group"] for r in rows}
        unseen=[p for p in available if p[0]["group"] not in train_groups]
        short_eval=unseen[0]+next(p for p in unseen[1:] if p[0]["group"]!=unseen[0][0]["group"])
        assert len(short_eval)==4 and train_groups.isdisjoint(r["group"] for r in short_eval)
    width=cache[rows[0]["case"]]["hidden"].shape[-1]
    initial=nn.Linear(width,1)
    nn.init.zeros_(initial.weight)
    nn.init.zeros_(initial.bias)
    bound={"feature_sha":receipt["feature_sha256"],"labels_sha":sha(args.labels),"public_sha":sha(args.public),
           "teacher_sha":receipt["teacher_sha256"],"engine_sha":sha(Path(__file__)),"seed":args.seed}
    if not args.short:
        short=read(args.short_receipt)
        assert short["bound"]==bound and short["state"]=="short_complete" and short["direct_grad"]>0
        assert short["short_evaluation_n"]==4
    traces={}
    short_predictions={}
    if args.short:
        short_predictions={r["case"]:{"group":r["group"],"gold":labels[r["case"]]["gold"],
                           "predictions":{"raw_prm":first_error(cache[r["case"]]["raw"])}} for r in short_eval}
    for arm in ARMS:
        model=copy.deepcopy(initial)
        opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=0)
        train_steps=[]
        visit_log=[]
        delta=None
        epochs=2 if args.short else 8
        for epoch in range(epochs):
            order=torch.randperm(len(rows),generator=torch.Generator().manual_seed(args.seed+epoch)).tolist()
            for start in range(0,len(order),16):
                batch=order[start:start+16]
                opt.zero_grad(set_to_none=True)
                values=[]
                for j in batch:
                    r=rows[j]
                    id_=r["case"]
                    item=cache[id_]
                    z=logits_for(model,item)
                    target=torch.tensor([float(v==1) for v in labels[id_]["step_labels"]])
                    seed=int(hashlib.sha256(f"{args.seed}|{epoch}|{id_}".encode()).hexdigest()[:15],16)
                    coins=torch.rand(len(z),generator=torch.Generator().manual_seed(seed))
                    cached=visits(item["raw"],coins)
                    online=visits(z,coins)
                    n=cached if arm=="cached_matched" else online
                    source={"public_opd":"raw","matched_opd":"matched","shuffled_opd":"shuffled",
                            "cached_matched":"matched"}.get(arm,"raw")
                    ce=supervised(z,target)
                    kl=bernoulli_kl(z[:n],item[source][:n])
                    values.append(ce if arm=="sft" else ce+kl)
                    if args.short and arm=="matched_opd" and delta is None:
                        diff=kl-bernoulli_kl(z[:n],item["raw"][:n])
                        grads=torch.autograd.grad(diff,tuple(model.parameters()),retain_graph=True)
                        delta=float(torch.cat([g.flatten() for g in grads]).norm())
                    visit_log.append(dict(case=id_,epoch=epoch,used=n,online=online,initial=cached,
                                          seed=seed,positions=len(z),teacher=source,ce=float(ce.detach()),kl=float(kl.detach())))
                loss=torch.stack(values).mean()
                loss.backward()
                grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
                assert grad>0
                opt.step()
                train_steps.append(dict(epoch=epoch,loss=float(loss.detach()),grad=grad))
        torch.save(model.state_dict(),args.out/(arm+".pt"))
        w=float(torch.cat([p.detach().flatten() for p in model.parameters()]).norm())
        assert w>0
        traces[arm]=dict(steps=len(train_steps),weight_change=w,num_visited=sum(x["used"] for x in visit_log),
                         online_paths_differ=sum(x["online"]!=x["initial"] for x in visit_log),
                         note_gradient_delta=delta)
        write(args.out/(arm+"_steps.json"),train_steps)
        write(args.out/(arm+"_visits.json"),visit_log)
        if args.short:
            with torch.no_grad():
                for r in short_eval:
                    short_predictions[r["case"]]["predictions"][arm]=first_error(logits_for(model,cache[r["case"]]))
    direct=traces["matched_opd"]["note_gradient_delta"]
    if args.short: assert direct>0
    if args.short:
        metrics={}
        for arm in ("raw_prm",*ARMS):
            pairs=[(v["gold"],v["predictions"][arm]) for v in short_predictions.values()]
            good=sum(y==0 and z==y for y,z in pairs)
            bad=sum(y>0 and z==y for y,z in pairs)
            assert sum(y>0 for y,_ in pairs)==sum(y==0 for y,_ in pairs)==2
            metrics[arm]={"correct_hits":good,"error_hits":bad,"n_correct":2,"n_error":2,
                          "harmonic_f1":good*bad/(good+bad) if good+bad else None}
        write(args.out/"readout.json",{"rows":short_predictions,"metrics":metrics,"external_calls":0})
    assert sha(args.features/"features.pt")==bound["feature_sha"]
    write(args.out/"receipt.json",dict(bound=bound,state="short_complete" if args.short else "complete",
          traces=traces,width=width,direct_grad=direct,row_count=len(rows),short_evaluation_n=len(short_predictions),
          weights={a:sha(args.out/(a+".pt")) for a in ARMS}))


@torch.inference_mode()
def infer(args):
    torch.set_num_threads(2)
    rows,cache,ref=bundle(args.features,args.public)
    assert not ref.get("donors") and all(set(v)=={"raw","hidden"} for v in cache.values())
    train_receipt=read(args.model/"receipt.json")
    assert train_receipt["state"]=="complete" and ref["teacher_sha256"]==train_receipt["bound"]["teacher_sha"]
    models={}
    for arm in ARMS:
        path=args.model/(arm+".pt")
        assert sha(path)==train_receipt["weights"][arm]
        head=nn.Linear(train_receipt["width"],1)
        head.load_state_dict(torch.load(path,weights_only=True))
        models[arm]=head.eval()
    predictions=[]
    for r in rows:
        item=cache[r["case"]]
        result={"raw_prm":first_error(item["raw"])}
        result.update({arm:first_error(logits_for(head,item)) for arm,head in models.items()})
        predictions.append(dict(case=r["case"],group=r["group"],source=r["source"],predictions=result))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(predictions,f,ensure_ascii=False,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest="action",required=True)
    trainer=sub.add_parser("train")
    trainer.add_argument("--labels",type=Path,required=True)
    trainer.add_argument("--seed",type=int,default=20261212)
    trainer.add_argument("--short",action="store_true")
    trainer.add_argument("--short-receipt",type=Path)
    evaluator=sub.add_parser("infer")
    evaluator.add_argument("--model",type=Path,required=True)
    for p in (trainer,evaluator):
        for k in ("features","public","out"):
            p.add_argument("--"+k,type=Path,required=True)
    opts=parser.parse_args()
    (train if opts.action=="train" else infer)(opts)
