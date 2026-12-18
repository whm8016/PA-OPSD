"""Compare repeated valid equalities against crossed outcomes, with identical budgets."""
from pathlib import Path
import sys
import numpy as np
from .prepare import read,sha,save
from .score import TASKS, rates,records,transfer,compare
from .paired import SEEDS,matched,draws,summarize,predictions


def run(root,d,seed):
    folder=root/f"plain{seed}"
    out=folder/"result"
    assert (folder/"exitcode").read_text().strip()=="0"
    assert read(out/"binding.json")["labels"]==[28726,32664]
    rec=read(out/"receipt.json")
    assert rec["seed"]==seed and rec["steps"]==72 and rec["verified"]
    assert read(out/"ordinary_done.json")["sha"]==rec["student"]
    parent=read(out/"binding.json")["parent"]
    control=read(root/f"open{seed}/result/receipt.json")["events"]
    for i in range(1,4):
        tag=f"g{i}_uniform"
        v=control[tag]
        base=root/(("cycle" if v["reused"] else "open")+str(seed))/"result"
        name=Path(v["path"]).name
        r=read(base/(name+"_tokens.json"))
        now=read(out/(tag+"_tokens.json"))
        assert len(now)==len(r)==384
        assert all(x==r[j-j%2] for j,x in enumerate(now))
        meta=read(out/(tag+"_update.json"))
        assert meta["parent"]==parent
        parent=meta["student"]
    assert parent==rec["student"]
    key=read(root/"data01/keys.json")
    baseline=root/f"eval{seed}/result"
    ref=read(d/f"{seed}_map.json")["open_uniform"]["source"]
    info={}
    data={}
    for t in TASKS+["step"]:
        xs=read(root/"eval01"/(t+".json"))
        ids=[x["id"] for x in xs]
        for suffix in ([""] if t=="step" else ["","_mask"]):
            s=t+suffix
            tokens=[]
            records(baseline/(ref+"_"+s+".json"),ids,tokens)
            res=records(out/("ordinary_"+s+".json"),ids,tokens)
            if t=="step":
                info[t]=transfer(xs,read(root/"eval01_stepkey.json"),res)
                data[t]=np.array([res[i]["logit"] for i in ids])
            else:
                info[s],data[s],data[s+"_z"]=rates(key[t],res,bool(suffix))
    print(seed,[info[t]["ok"] for t in TASKS],info["step"]["all"]["macro_f1"])
    save(d/f"{seed}_ordinary.json",info)
    np.savez(d/f"{seed}_ordinary.npz",**data)


def aggregate(root,d):
    key=read(root/"data01/keys.json")
    base=predictions(d)
    raw={}
    for seed in SEEDS:
        with np.load(d/f"{seed}_ordinary.npz") as f:
            raw[seed]=dict(f)
    info={}
    for suffix in ("","_mask"):
        rng=np.random.default_rng(20261216)
        allscores=[]
        boot=[]
        results={}
        for t in TASKS:
            z=np.stack([raw[s][t+suffix] for s in SEEDS]).astype(float)
            alt=np.stack([base[s,"open_uniform"][t+suffix] for s in SEEDS])
            delta=alt-z
            groups=[k["q"]+" "+k["goal"] for k in key[t]]
            from .prepare import stem
            groups=[stem(q) for q in groups]
            boot.append(np.concatenate([w@delta.mean(0) for w in draws(groups,rng)]))
            allscores.append(z)
            results[t]=dict(ordinary=z.mean().item(),crossed=alt.mean().item(),diff=compare(delta,groups))
        a=np.array([x.mean(1) for x in allscores]).mean(0)
        b=np.array([results[t]["diff"]["seeds"] for t in TASKS]).mean(0)
        items=[x for t in TASKS for x in key[t]]
        idx=np.array(matched(items))
        old=np.concatenate(allscores,1)[:,idx].all(2)
        new=np.stack([np.concatenate([base[s,"open_uniform"][t+suffix] for t in TASKS]) for s in SEEDS])[:,idx].all(2)
        clusters=[str((items[i]["a"],items[i]["b"])) for i,j in idx]
        results["matched"]=dict(ordinary=old.mean().item(),crossed=new.mean().item(),diff=compare(new.astype(float)-old,clusters))
        results["equal_task"]=dict(ordinary=a.mean().item(),crossed=(a+b).mean().item(),diff=summarize(b,np.mean(boot,axis=0)))
        print(suffix,results["equal_task"])
        info["masked" if suffix else "visible"]=results
    from .paired import step_eval,ARMS
    v={**base,**{(s,"start"):raw[s] for s in SEEDS}}
    info["step"]=step_eval(root,v)["contrasts"]["open_uniform-start"]
    info["ordinary_step"]=[read(d/f"{s}_ordinary.json")["step"] for s in SEEDS]
    save(d/"ordinary.json",info)


if __name__=="__main__":
    root=Path(sys.argv[1])
    d=root/sys.argv[2]
    if sys.argv[3]=="all":
        aggregate(root,d)
    else:
        run(root,d,int(sys.argv[3]))
