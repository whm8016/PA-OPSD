"""No semantic judge. Regenerate each local label from the current card, then compare paired tokens."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from .prepare import read, save, sha
from .score import compare
from scripts.experiments.tutor_loop import task as t
import sys


def panel(root, old):
    p=root/"cards01"
    p.mkdir()
    x=read(old/"panel01/dev.json")
    save(p/"dev.json",[{k:v[k] for k in ("uid","k","h")} for v in x])
    bank=read(old/"panel01/items.json")
    save(p/"items.json",{k:{a:v[a] for a in ["kc","stem"]} for k,v in bank.items()})
    save(p/"manifest.json",dict(files={f.name:sha(f) for f in p.glob("*.json")}))


def check(root,old,stage):
    d=root/stage/"result"
    assert (d.parent/"exitcode").read_text().strip()=="0"
    source=old/"read04/result"
    baseline=read(source/"skill_transfer.json")
    cfg=read(d/"config.json")
    orig=read(source/"config.json")
    for mod in ("engine.py","task.py","train.py"):
        assert cfg["code"][mod]==orig["code"][mod]
    assert cfg["data"]==sha(root/"cards02/manifest.json")
    assert read(d/"binding.json")["parent"]==read(source/"receipt.json")["arms"]["skill"]
    receipt=read(d/"receipt.json")
    assert receipt["updates"]==0
    if stage in ("retain01","retain03"):
        first=read(d/"probe.json")
        expected=[baseline[j] for j in receipt["indices"]]
        assert len(first)==(16 if stage=="retain01" else 48) and all(v["prompt"]==w["prompt"] and v["uid"]==w["uid"] for v,w in zip(expected,first,strict=True))
        out=dict(n=len(first),same=sum(v["tokens"]==w["tokens"] for v,w in zip(expected,first)),same_status=sum(v["ok"]==w["ok"] for v,w in zip(expected,first)))
        print(out)
        save(d.parent/"local.json",out)
        return
    t.load(root/"cards01")
    dev=read(root/"cards01/dev.json")
    info={}
    scores={}
    for name,v in {"start":None,**receipt["models"]}.items():
        if v:
            seed,arm=name[1:].split("_")
            record=read(root/f"cycle{seed}/result/receipt.json")
            assert record["models"][arm]["sha"]==v["sha"]
            arr=read(d/(v["source"]+".json"))
        else:
            arr=baseline
        assert len(arr)==140
        for x,b,r in zip(dev,baseline,arr,strict=True):
            assert r["uid"]==b["uid"]==x["uid"] and r["prompt"]==b["prompt"]
            assert sorted(t.truth(x))==r["gold"]==b["gold"]
            assert all(r[k]==u for k,u in t.check(x,r["text"]).items())
        scores[name]=np.array([int(r["ok"]) for r in arr])
        info[name]={k:sum(r[k] for r in arr) for k in ("ok","ask","leak","false","miss","hit")}
        info[name]["cite"]=sum(r["ok"] for r in arr if r["gold"])
        info[name]["empty"]=sum(r["ok"] for r in arr if not r["gold"])
        print(name,info[name])
    delta={}
    for arm in ("adaptive","uniform","frozen"):
        z=np.stack([scores[f"s{seed}_{arm}"] for seed in (42,314,2718)])
        delta[arm]=compare(z-scores["start"],[x["k"] for x in dev])
    save(d.parent/"local.json",dict(raw=info,contrasts=delta,denominator=len(dev),positive=sum(bool(t.truth(x)) for x in dev)))


if __name__=="__main__":
    root=Path(sys.argv[1])
    old=root.parent/"tutor_loop_20261215_r1"
    if sys.argv[2]=="prepare":
        panel(root,old)
    else:
        check(root,old,sys.argv[2])
