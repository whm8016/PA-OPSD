"""Delayed feedback from held-out training questions. No dev labels, API or LM updates."""
import sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from .pack import rows, write, load, dump, digest
from .model import descriptor, make, choose, outcome, read_tags, simple
from .learn import SEEDS

def feat(r,b,mode):
    return dict(bias=1.,**descriptor(r,b,mode))

def fit(items,mode):
    v=DictVectorizer()
    X=v.fit_transform([feat(r,b,mode) for r,b,_ in items]).toarray()
    y=np.array([d for r,b,d in items],float)
    # L2 on all coefficients, including bias. Use the small dual system.
    def val(w):
        a=X@w-y
        return (a@a+w@w)/2, X.T@a+w
    zero=np.zeros(X.shape[1])
    prior,g=val(zero)
    norm=np.linalg.norm(g)
    assert norm>0
    step=1e-6*g/norm
    num=(val(step)[0]-val(-step)[0])/2e-6
    assert abs(num-norm)<1e-6
    w=X.T@np.linalg.solve(X@X.T+np.eye(len(y)),y)
    after,last=val(w)
    assert np.linalg.norm(last)<1e-7 and after<prior
    return dict(w=dict(zip(v.get_feature_names_out().tolist(),w.tolist())),log=dict(
        n=len(y),pairs=int(np.sum(y!=0)),wins=int(np.sum(y>0)),before=prior,after=after,norm=norm,finite=num,
        delta=np.linalg.norm(w),grad=np.linalg.norm(last),solves=1))

def select(r,b,w,mode):
    return sum(w.get(k,0.)*a for k,a in feat(r,b,mode).items())

def run(out,short):
    out.mkdir()
    root=out.parent
    files=[root/"fit01/lock.json",root/"pack02/lock.json",root/"选择性停笔约定.md",Path(__file__)]
    for f in files[:2]+([] if short else [root/"acceptshort01/lock.json"]):
        for name,h in load(f).items():
            assert digest(Path(name))==h
    tr=read_tags(root/"pack02","train")
    dev=rows(root/"pack02/all.jsonl")
    for seed in SEEDS[:1] if short else SEEDS:
        src=root/"fit01"/str(seed)
        plans=load(src/"log.json")
        orig=load(src/"models.json")
        models={}
        for tag in ["live"] if short else ["live","fixed"]:
            selected=[]
            past=set()
            archive=[]
            for j,part in enumerate(plans[:1] if short else plans):
                assert not past.intersection(part["batch"])
                past.update(part["batch"])
                assert not past.intersection(part["gate"])
                for i in part["source"][tag]["ids"]:
                    assert i in part["batch"]
                    r=tr[i]
                    if j:
                        x=make(r)
                        b=x["B"][choose(x,orig[tag+str(j)])]
                    else:
                        b=simple(r)["char110"]
                    y=outcome(r,b)["ok"]-outcome(r,len(r["ends"]))["ok"]
                    archive.append(dict(stage=j+1,i=i,b=b,q=r["q"],y=y))
                    selected.append((r,b,y))
                for mode in ["full","length"]:
                    models[tag+str(j+1)+mode]=fit(selected,mode)
            write(out/f"{seed}_{tag}.jsonl",archive)
        fn=out/f"{seed}_weights.json"
        dump(fn,models)
        assert load(fn)==models
        print(seed,models["live1full" if short else "live3full"]["log"])
        if short:
            break
        data=[]
        for r,x in zip(dev,rows(src/"choices.jsonl"),strict=True):
            assert all(r[k]==x[k] for k in ("arm","i","q"))
            picks={}
            values={}
            for arm in ["live3","fixed3"]:
                b=x["picks"][arm]
                picks[arm+"_half"]=arm if r["ends"][b-1]*2>=len(r["t"]) else "full"
                for judge in ["live3","fixed3"]:
                    for mode in ["full","length"]:
                        key=arm+"_"+judge+"_"+mode
                        value=select(r,b,models[judge+mode]["w"],mode)
                        values[key]=value
                        picks[key]=arm if value>0 else "full"
            data.append(dict(arm=r["arm"],i=r["i"],q=r["q"],choices=picks,values=values))
        write(out/f"{seed}.jsonl",data)
    dump(out/"lock.json",{str(f):digest(f) for f in files+list(out.glob("*.json*"))})

if __name__=="__main__":
    run(Path(sys.argv[1]),"short" in sys.argv)
