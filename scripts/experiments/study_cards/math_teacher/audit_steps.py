"""Independent CPU reconstruction of student changes and first matched feedback intervention."""
from collections import Counter
from statistics import mean
from math import isclose,sqrt
from safetensors.numpy import load_file
import numpy as np
from . import ROOT
from .ship import pin
from .mechanism import TRAIN
from .verify_mechanism import signature
from ...tutor_repair.task import digest,read,write,rows,add

def delta(weights,before):
    # Recompute in float64 from the published checkpoints, independent of training logs.
    assert weights.keys()==before.keys()
    changed=0
    dist=0.
    sq=[]
    for k in sorted(weights):
        a,b=weights[k].astype("float64"),before[k].astype("float64")
        assert a.shape==b.shape
        d=a-b
        dist+=float((d*d).sum())
        changed+=int((d!=0).any())
        if ".lora_A." in k:
            key=k.replace(".lora_A.",".lora_B.")
            up=np.concatenate((weights[key],-before[key]),axis=1).astype("float64")
            down=np.concatenate((a,b),axis=0)
            sq.append(4.*float(np.vdot(up.T@up,(down@down.T).T)))
    return dict(tensors=changed,products=sum(t>0 for t in sq),l2=sqrt(dist),effective=sqrt(sum(sq)))

def ratio(v):
    q=[x*x for x in v["gradient"]]
    return sum(q[:8])/sum(q)

def norm(a,b):
    assert a["student"]==b["student"] and a["i"]==b["i"]
    assert a["tokens"]==b["tokens"] and a["target"]==b["target"]
    assert a["ce"]==b["ce"] and a["ce_grad"]==b["ce_grad"]
    assert len(a["teacher"])==len(b["teacher"])
    if a["teacher"]==b["teacher"]:
        assert a["kl"]==b["kl"] and a["kl_grad"]==b["kl_grad"]
    return dict(same_teacher=a["teacher"]==b["teacher"],same_student=True,
           different_teacher_tokens=sum(x!=y for x,y in zip(a["teacher"],b["teacher"],strict=True)),
           kl_left=a["kl"],kl_right=b["kl"],change=a["kl"]-b["kl"])

def run(out,first,second,memory):
    root=ROOT.parent/"tutor_lineage_20261216_r1/weights01/live3/adapter_model.safetensors"
    source=read(pin(memory,"memory.json"))
    assert source["source"]==first and source["record"]==digest(pin(first,"verified.json"))
    results={}
    stage={}
    locations={}
    stats=Counter()
    for gen,proof in enumerate((first,second),1):
        receipt=read(pin(proof,"verified.json"))
        s=receipt["stage"]
        assert s=="g"+str(gen) and receipt["strict_determinism"]
        r=ROOT/receipt["name"]/"result"
        manifest=read(pin(receipt["name"],"schedule.json"))
        cfg=read(r/"config.json")
        assert manifest["parent"]["adapter_model.safetensors"]==digest(root)
        assert manifest["snapshot"]==signature(root)
        assert cfg["trainable"]==20185088 and cfg["dropout"]==0
        if gen==2:
            assert manifest["feedback"]==digest(pin(memory,"memory.json"))
            assert read(r.parent/"payload/notes.json")==source["texts"]
        locations[manifest["snapshot"]]=root
        data=rows(r/"rollouts.jsonl")
        steps=rows(r/"steps.jsonl")
        assert len(steps)*2==len(data)
        stats["steps"]+=len(steps)
        logs={(t["key"],t["step"],t["i"]):t for t in data}
        stage[s]=dict(archive=receipt["archive"],elapsed=receipt["elapsed"],source=digest(pin(proof,"verified.json")))
        for tag,m in receipt["checkpoints"].items():
            arm,seed=tag.split("_")
            header=s+"_"+tag
            target=r/tag/"adapter_model.safetensors"
            assert digest(target)==m["files"][target.name]
            assert signature(target)==m["weights"]
            weights=load_file(str(target))
            d=delta(weights,load_file(str(locations[m["parent"]])))
            assert d["tensors"]==392 and d["products"]==196
            assert sum(t.size for t in weights.values())==20185088
            for f in ("l2","effective"):
                assert isclose(d[f],receipt["metrics"][tag][f],rel_tol=1e-5)
            locations[m["weights"]]=target
            xs=[t for t in data if t["key"]==tag]
            seq=[t for t in steps if t["key"]==tag]
            assert len(seq)==6 and len(xs)==12 and Counter(t["i"] for t in xs)==Counter({i:2 for i in TRAIN})
            assert all(x["teacher"]==manifest["snapshot"] and x["active"]>0 and x["lr"]==5e-5 for x in seq)
            desc=dict(**d,origin=m["parent"],end=m["weights"],n=len(xs),steps=len(seq),
                active=min(x["active"] for x in seq),loss_first=seq[0]["loss"],loss_last=seq[-1]["loss"])
            for kind in ["ce","kl"]:
                arr=[t[kind+"_grad"] for t in xs if t[kind+"_grad"]]
                assert len(arr)==(0 if kind=="kl" and arm=="ce" else len(xs))
                if not arr:continue
                n=sum(len(t["gradient"]) for t in arr)
                pos=sum(t["positive"] for t in arr)
                stats[kind]+=n
                stats[kind+"_direct"]+=pos
                desc[kind]=dict(n=n,direct=pos,share8=mean(map(ratio,arr)),max_error=max(t["relative_error"] for t in arr))
            if arm!="ce":
                desc["stop"]=sum(t["ended"] for t in xs)
                stats["stopped"]+=desc["stop"]
                stats["drafts"]+=len(xs)
                assert all(t["max_teacher_logit_change"]==0 and t["max_student_logit_change"]>0 for t in seq)
                desc["t_min"]=min(t["max_student_logit_change"] for t in seq)
            results[header]=desc
            add(out/"samples.jsonl",dict(label=header,**desc))
        if gen==2:
            for seed,orders in manifest["orders"].items():
                exposed=False
                for step,job in enumerate(orders,1):
                    same=not exposed
                    for i in job["ids"]:
                        new,sham,base=(logs[a+"_"+seed,step,i] for a in ("updated","sham","live"))
                        assert (new["teacher"]!=sham["teacher"])==(i in (99,231))
                        assert len(new["teacher"])==len(sham["teacher"])
                        assert sham["teacher"]!=base["teacher"]
                        assert (new["student"]==sham["student"])==same
                        if same:
                            z=norm(new,sham)
                            if not z["same_teacher"]:
                                exposed=True
                                assert new["kl_grad"]!=sham["kl_grad"]
                            z.update(i=i,step=step,seed=seed)
                            if step==1 and i not in (99,231):
                                # Both arms add a newline even for an empty note.
                                z.update(newline=norm(sham,base))
                            add(out/"causal.jsonl",z)
                    assert (next(t["after"] for t in steps if t["key"]=="updated_"+seed and t["step"]==step)
                         == next(t["after"] for t in steps if t["key"]=="sham_"+seed and t["step"]==step)) == (not exposed)
                assert exposed
    assert stats["steps"]==96 and len(results)==16
    write(out/"audit.json",dict(groups=results,stats=stats,plans=stage,api=0,
        fixed=digest(root),origin=signature(root),rule=digest(pin(memory,"memory.json"))))
    print(stats)
    for row in rows(out/"causal.jsonl"):
        print(row["i"],row["step"],row["seed"],row["same_teacher"],round(row["change"],7),row.get("newline",{}).get("change"))
