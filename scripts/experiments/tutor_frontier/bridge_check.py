"""Paired test of two pedagogical subgoals on each of 24 original Chinese stems."""
from pathlib import Path
import sys
import numpy as np
from .prepare import read, save, sha
from .task import contrast
from .score import compare, rates, records
from .paired import SEEDS


def check(root, stage):
    short=stage in ('retain01','retain03')
    d=root/stage
    panel=root/"cards02"
    m=read(panel/"manifest.json")["files"]
    for f,h in m.items():
        assert sha(panel/f)==h
    assert (d/"exitcode").read_text().strip()=="0"
    rows=read(panel/"bridge.json")
    keys=read(root/"bridge_keys.json")
    groups=[k["index"] for k in keys[::2]]
    assert len(set(groups))==len(groups)==24
    table={v["id"]:v for v in rows}
    for a,b in zip(keys[::2],keys[1::2],strict=True):
        assert a["index"]==b["index"] and a["q"]==b["q"] and a["goal"]!=b["goal"]
        assert a["op"]==b["wrong"] and a["wrong"]==b["op"]
        assert (a["a"],a["b"])==(b["a"],b["b"])
        for x in [a,b]:
            for ident,z in zip(x["ids"],contrast(x,x["wrong"]),strict=True):
                assert table.pop(ident)==dict(id=ident,**z)
    assert not table
    f=d/"result"
    assert read(f/"binding.json")["labels"]==[28726,32664]
    if short:
        ids=[z["id"] for z in rows[:16]]
        out={}
        for mask in ["","_mask"]:
            data=records(f/("probe_bridge"+mask+".json"),ids,[])
            y={sid:i<2 for x in keys for i,sid in enumerate(x["ids"])}
            out["blind" if mask else "visible"]=sum((v["logit"]>0)==y[k] for k,v in data.items())
        print(out)
        save(d/"bridge_check.json",out)
        return
    ids=[z["id"] for z in rows]
    models=read(f/"receipt.json")["models"]
    scores={}
    raw={}
    for mask in ["","_mask"]:
        ref=[]
        for arm in ["start","adaptive","frozen","uniform"]:
            scores[arm+mask]=[]
            for seed in SEEDS:
                tag="start" if arm=="start" else models[f"s{seed}_{arm}"]["source"]
                data=records(f/(tag+"_bridge"+mask+".json"),ids,ref)
                stats, hits, z=rates(keys,data,bool(mask))
                ok=hits.reshape(-1,2).all(1)
                scores[arm+mask].append(ok.astype(float))
                raw[tag+mask]=dict(details=stats,ok=ok.tolist(),logits=z.tolist())
    tables={k:dict(wins=np.sum(v,axis=1).astype(int).tolist(),mean=float(np.mean(v))) for k,v in scores.items()}
    contrasts={k:compare(np.array(scores["adaptive"])-v,groups) for k,v in scores.items()}
    print(tables)
    save(d/"bridge_check.json",dict(groups=groups,raw=raw,table=tables,adaptive_minus=contrasts))


if __name__=="__main__":
    check(Path(sys.argv[1]),sys.argv[2])
