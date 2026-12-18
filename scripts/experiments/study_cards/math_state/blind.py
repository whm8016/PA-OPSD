"""A local reading copy. Never show condition/position to the reader. Reuse exact duplicate manuscripts per learner."""
import hashlib
from .common import checked, data, lines,dump, BASE
from . import SEED
def run(out,run,label,proof,pilot=None):
    d=BASE/run
    meta=data.read_json(d/"inputs.json")
    receipt=data.read_json(d/proof/"audit.json")
    source=d/label/"responses.jsonl"
    assert receipt["label"]==label and receipt["source"]==data.digest(source)
    panel={x["i"]:x for x in data.read_jsonl(checked(meta["panel"],"samples.jsonl"))}
    prior=data.read_jsonl(checked(pilot,"blind.jsonl")) if pilot else []
    def key(i,text):
        return hashlib.sha256((str(SEED)+"/"+str(i)+"/"+text).encode()).hexdigest()
    done={key(x["i"],x["content"]):x["num"] for x in prior}
    rec=data.read_jsonl(source)
    unique={key(x["i"],x["content"]):x for x in rec if key(x["i"],x["content"]) not in done}
    entries=[]
    for j,k in enumerate(sorted(unique),len(prior)+1):
        r=unique[k]
        x=panel[r["i"]]
        entry=dict(num=j,i=r["i"],q=x["q"],visible=x["results"],content=r["content"])
        entries.append(entry)
        done[k]=j
    mapping=[dict(num=done[key(r["i"],r["content"])],**{k:r[k] for k in ["i","arm","order","ended","prediction"]}) for r in rec]
    lines(out/"blind.jsonl",entries)
    lines(out/"mapping.jsonl",mapping)
    dump(out/"settings.json",dict(archived=label,receipt=receipt,unique_new=len(entries),all_outputs=len(mapping),pilot=pilot,
        seed=SEED,rule=meta["plan"],api=0))
    print(len(entries),len(mapping))
