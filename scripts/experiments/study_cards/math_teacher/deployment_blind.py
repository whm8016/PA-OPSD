"""Hide model, seed, arm and exposure before reviewing de-duplicated public generations."""
from collections import Counter,defaultdict
import json,random
from .blind import key
from .ship import pin
from . import SEED,ROOT
from .mechanism import TRAIN
from ...tutor_repair.task import add,read,write,rows,digest

def run(out,first,second):
    paper=defaultdict(list)
    origins={}
    left=None
    count=0
    for name,stage in ((first,"first"),(second,"second")):
        check=read(pin(name,"verified.json"))
        assert check["stage"]==stage and check["api"]==check["steps"]==0
        assert check["raw"]==digest(pin(name,"samples.jsonl"))
        assert check["plan"]==digest(ROOT/"小样本机制验证.md")
        assert left is None or all(check[k]==left[k] for k in ("sample_sha","batch","worker","deploy","base","snapshot","plan"))
        left=check
        origins[name]=check["raw"]
        data=rows(pin(name,"samples.jsonl"))
        assert not set(t["i"] for t in data)&set(TRAIN)
        assert len(data)==check["n"]==52*len(check["readouts"])
        assert len({(t["i"],t["label"]) for t in data})==len(data)
        assert all(x==52 for x in Counter(t["label"] for t in data).values())
        for r in data:
            paper[key(r["q"],r["content"],r["results"]),r["ended"]].append(dict(i=r["i"],label=r["label"],ended=r["ended"]))
        count+=len(data)
    order=sorted(paper)
    random.Random(SEED).shuffle(order)
    for j,(k,ended) in enumerate(order,1):
        q,draft,facts=json.loads(k)
        add(out/"paper.jsonl",dict(num=j,q=q,draft=draft,visible=facts,ended=ended))
        add(out/"key.jsonl",dict(num=j,links=paper[k,ended],old=[]))
    write(out/"receipt.json",dict(n=count,unique=len(order),cases=origins,
          labels=digest(out/"paper.jsonl"),mapping=digest(out/"key.jsonl"),seed=SEED,api=0))
    print("drafts",count,"distinct",len(order))
