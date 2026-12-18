"""No rollback. Replace conflicting arithmetic outcomes with exact repeats, matching open_uniform."""
from pathlib import Path
import sys
import torch
from . import run as r
from .training import draw, pick, update
from .task import contrast
from .readout import evaluate
from scripts.experiments.tutor_loop import engine as e
from scripts.experiments.tutor_loop.train import weightpath


def repeat(pairs):
    rows=[]
    for x,w in pairs:
        a,_,c,_=contrast(x,w)
        rows.extend([a,a,c,c])
    return rows


def main():
    r.init()
    stage=sys.argv[2]
    if stage=="plain01":
        rows=repeat(draw(e.pool("probe")[:4],42))
        dest=update(r,"one",r.parent,rows)
        evaluate("check",dest,True)
        e.save("receipt",dict(ok=True,steps=1))
        return
    seed=int(stage[5:])
    assert seed in (42,314,2718)
    pre=e.root.parent/"plain01"
    assert (pre/"exitcode").read_text().strip()=="0"
    assert e.t.read(pre/"result/receipt.json")["ok"]
    assert e.sha(e.panel/"manifest.json")==e.t.read(pre/"result/config.json")["data"]
    base=e.root.parent/f"cycle{seed}"
    target=e.root.parent/f"open{seed}"
    for d in (base,target):
        assert (d/"exitcode").read_text().strip()=="0"
        for f in ["task.py","training.py","run.py"]:
            assert e.sha(Path(__file__).with_name(f))==e.t.read(d/"result/binding.json")["code"][f]
    for f in ["ordinary.py","readout.py"]:
        assert e.sha(Path(__file__).with_name(f))==e.t.read(pre/"result/binding.json")["code"][f]
    current=r.parent
    events=e.t.read(target/"result/receipt.json")["events"]
    for i in [1,2,3]:
        name=f"g{i}_uniform"
        z=events[name]
        source=Path(z["path"])
        ref=e.t.read(source.parent/(source.name+"_tokens.json"))
        bank=e.t.read(base/"result"/f"g{i}_bank.json")["uniform"]
        rnd=seed+100*i
        pairs=draw(e.pool(f"round{i}"),rnd)
        indices=pick(pairs,None,"uniform",24,rnd)
        assert indices==bank["indices"]
        selected=[pairs[j] for j in indices]
        assert [[x["uid"],w] for x,w in selected]==bank["examples"]
        rows=repeat(selected)
        assert len(ref)==len(rows)==384
        assert all(r.tokens(x)==ref[j-j%2]["tokens"] for j,x in enumerate(rows))
        e.save(f"g{i}_bank",bank)
        torch.manual_seed(seed+i)
        current=update(r,name,current,rows)
    evaluate("ordinary",current,False)
    e.save("receipt",dict(verified=True,seed=seed,student=e.sha(weightpath(current)),steps=72))


if __name__=="__main__":
    main()
