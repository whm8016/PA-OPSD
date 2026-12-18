"""Independent reconstruction of mining and sensitivity to logits exactly tied in bf16."""
from pathlib import Path
import random,sys
import numpy as np
from .prepare import read,save


def choose(xs, seed, logits, strict=True):
    rng=random.Random(seed+197)
    chosen=[]
    for op in "+-*/":
        ids=[j for j,x in enumerate(xs) if x["op"]==op]
        rng.shuffle(ids)
        if logits is not None:
            def key(j):
                v=logits[j]
                margin=v*[1,1,-1,-1]
                match=(margin>0 if strict else (v>0)==[True,True,False,False])
                return (int((match[::2]!=match[1::2]).sum()),
                        0<int(match.sum())<4,-min(margin))
            ids.sort(key=key,reverse=True)
        chosen+=ids[:24]
    rng.shuffle(chosen)
    return chosen


def main(p):
    rows=[]
    for s in (42,314,2718):
        d=p/f"cycle{s}/result"
        u=p/f"open{s}/result"
        control=read(u/"receipt.json")["events"]
        for r in (1,2,3):
            xs=read(p/f"data01/packet/round{r}.json")
            seed=s+100*r
            bank=read(d/f"g{r}_bank.json")
            g=random.Random(seed)
            pairs=[[x["uid"],g.choice(x["alts"])] for x in xs]
            assert pairs==read(d/f"g{r}_pool.json")
            pools={"adaptive":d/f"g{r}_{'online' if r>1 else 'fixed'}_pool.json",
                   "frozen":d/f"g{r}_fixed_pool.json","uniform":None}
            event=control[f"g{r}_adaptive"]
            if not event["reused"]:
                pools["open_adaptive"]=u/f"g{r}_adaptive_pool.json"
            for a,path in pools.items():
                scores=None if path is None else np.array([v["logit"] for v in read(path)]).reshape(192,4)
                expected=choose(xs,seed,scores)
                if a=="open_adaptive":
                    assert expected==event["indices"]
                else:
                    assert expected==bank[a]["indices"]
                    assert [pairs[j] for j in expected]==bank[a]["examples"]
                alt=choose(xs,seed,scores,False)
                rows.append(dict(seed=s,round=r,arm=a,ties=int((scores==0).sum()) if path else 0,
                                 different=len(set(expected)-set(alt)),order=sum(j!=k for j,k in zip(expected,alt))))
    print(len(rows),"counts",sum(v["different"] for v in rows))
    print([v for v in rows if v["order"]])
    save(p/"selection.json",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
