"""Offline package, split, label and gradient checks. No API or GPU."""
import sys
import json
from pathlib import Path
from . import train, divergence
from ..sft_foundation23.common import prompt, encode, save
from ..v4_opsd128.materials import when
from .train import sha, rows, read, dump


def gradients():
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(42)
    checks = []
    for dtype in (torch.float32, torch.bfloat16):
        for width in (17, 152064):
            for arm in "BERH":
                ref = torch.randn(5, width, dtype=dtype)
                ref[0,0] = 35
                y = (ref.clone() if arm == "B" else torch.randn_like(ref)).requires_grad_()
                loss, data = divergence.objective(y, ref, arm)
                (loss/8).backward()
                assert data["high"] == 4
                check = divergence.check_gradient(y, ref, arm, data)
                divergence.verify_stats(dict(divergence=data, tokens=[1]*5, kl=loss.item()), arm)
                p = ref.double().softmax(-1)
                q = y.detach().double().requires_grad_()
                prob = q.softmax(-1)
                forward = (p * (p/prob).log()).sum(-1)
                reverse = (prob * (prob/p).log()).sum(-1)
                mix = {"B":forward, "E":forward, "R":reverse,
                       "H":torch.cat([reverse[:1], (reverse[1:]+forward[1:])/2])}[arm]
                (mix.mean()/8).backward()
                assert abs(loss.item()-mix.mean().item()) < 5e-6
                assert (y.grad.double()-q.grad).norm() <= .012*q.grad.norm()+1e-6
                checks.append(dict(dtype=str(dtype), width=width, arm=arm, **check))
    return checks


def audit(out):
    from . import score, analyze, handoff, queue, idle, lane
    assert sorted("".join(handoff.LANES.values())) == sorted(divergence.MODES)
    assert all(len(handoff.tasks(arms))==2*len(arms) for arms in handoff.LANES.values())
    print("Prior queues",handoff.pending(),flush=True)
    assert set(score.ARMS) == set(divergence.MODES) == set(analyze.NAMES)-{"S"}
    dump(out/"gradients.json", gradients())
    ref = {x["id"]:x for x in rows(train.RAW/"tokens.jsonl")}
    evidence = rows(train.NOTES/"audit.jsonl")
    manifests = {}
    for arm in "ABERH":
        full = train.package(out/(arm+"_full"),arm,False,"offline",train.NOTES)
        short = train.package(out/(arm+"_short"),arm,True,"offline",train.NOTES)
        for name in ["fit.jsonl","dev.jsonl"]:
            assert rows(full/name)[:4] == rows(short/name)
        for p in full.iterdir():
            if p.name not in ["bind.json","fit.jsonl","dev.jsonl"]:
                assert sha(p)==sha(short/p.name)
        x, d = rows(full/"fit.jsonl"), rows(full/"dev.jsonl")
        assert len(x)==128 and len(d)==140
        assert all(set(r["teachers"]) == (set() if arm=="A" else {arm}) for r in x)
        if arm=="A":
            base, dev = x, d
        assert dev == d
        for a,b in zip(base,x,strict=True):
            assert all(a[k] == b[k] for k in a if k!="teachers")
        if arm=="E":
            teachers = [r["teachers"]["E"] for r in x]
        if arm in "RH":
            assert teachers == [r["teachers"][arm] for r in x]
        manifests[arm] = [sha(p/"bind.json") for p in [short,full]]
    ids = lambda data:{x["id"].split("||")[0] for x in data}
    qs = lambda data:{x["public"][1]["content"].splitlines()[1] for x in data}
    assert not ids(base)&ids(dev) and not qs(base)&qs(dev)
    assert (len(ids(base)), len(ids(dev)),len(qs(base)),len(qs(dev))) == (128,140,57,92)
    same, total, context = 0,0,0
    for r in base+dev:
        p = prompt(r["public"])
        assert ref[r["id"]]["prompt"] == p
        current,rest = r["public"][1]["content"].split("学情记录\n")
        for item in json.loads(rest.splitlines()[0])["可引用历史"]:
            assert when(item) <= when(current)
            same += int(when(item) == when(current))
            total += 1
        context = max(context, len(p)+384)
    for r,note,e in zip(base,teachers,evidence,strict=True):
        assert r["content"] == e["original"] and r["id"] == e["id"]
        assert r["full"] == encode(r["content"])+[151645] and len(r["full"])<=320
        context = max(context, len(prompt(note))+384)
    assert context<=32768
    save(out/"samples.jsonl", base+dev)
    metrics = dict(parent=train.PIN, raw=sha(train.RAW/"sft420.jsonl"), notes=sha(train.NOTES/"fit.jsonl"),
                   manifests=manifests, fit=128, dev=140, questions=[57,92], same_time=same,
                   events=total, max_context=context, ce=sum(len(r["full"]) for r in base),
                   max_label=max(len(r["full"]) for r in base), gradient_tests=16, gpu=0, api=0,
                   sources={p.name:sha(p) for p in train.SRC.glob("*.py")})
    dump(out/"verified.json",metrics)
    print(metrics)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
