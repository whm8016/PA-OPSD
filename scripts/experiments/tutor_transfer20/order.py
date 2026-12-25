"""A trivial fixed-position comparator for the archived public evidence lists."""
import sys
from collections import Counter
from . import ROOT,DEV,DEV_SHA,LOSS,P,lines,rows,sha,dump,read,SRC
from .panel import unique_labels
from ..dk_teacher128 import qid

def describe_item(x):
    facts,unique=unique_labels(x)
    states={v["num"]:("right" if v["correct"] else "wrong") for v in unique}
    ordered="".join("C" if y["correct"] else "W" for y in facts)
    available=any(v["correct"] for v in unique)
    def method(ls):
        if not ls:return dict(num=None,label="empty")
        k=ls[0]["num"]
        return dict(num=k,label=states.get(k,"mixed"))
    return dict(id=x["id"],qid=qid(x),order=ordered,facts=facts,available=available,first=method(facts),
                reverse=method(facts[::-1]),latest=method(sorted(facts,key=lambda v:v["stamp"],reverse=True)),
                mixed=len(set(states.values()))==2,blocked=ordered=="".join(sorted(ordered)))

def collect(path):
    records=[describe_item(x) for x in rows(path)]
    meta=dict(n=len(records),input_sha=sha(path),patterns=dict(Counter(v["order"] for v in records)),
              any_right=sum(v["available"] for v in records),mixed=sum(v["mixed"] for v in records),
              mixed_in_blocks=sum(v["mixed"] and v["blocked"] for v in records))
    for k in ("first","reverse","latest"):
        meta[k]=dict(Counter(v[k]["label"] for v in records))
    return records,meta

if __name__=="__main__":
    import re
    (tag,)=sys.argv[1:]
    assert re.fullmatch("[a-z0-9_]+",tag)
    root=ROOT/tag
    root.mkdir()
    assert sha(DEV)==DEV_SHA
    stats={}
    for label,path in (("fit",P/"fit.jsonl"),("dev",DEV)):
        data,meta=collect(path)
        assert [x["id"] for x in data]==read(LOSS/"plan.json")[label+"_ids"]
        lines(root/(label+".jsonl"),data)
        stats[label]=meta
    dump(root/"summary.json",stats)
    dump(root/"verified.json",dict(steps=0,gpu=0,api=0,code=sha(SRC/"order.py"),
         sha={f.name:sha(f) for f in root.iterdir()}))
    print(stats)
