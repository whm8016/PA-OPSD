"""Preflight of teaching-v4 first snapshot + identical reviewed 128 continuation."""
from .common import *
import sys

def history(entry):
    return json.loads(entry["public"][1]["content"].split("学情记录\n")[1].splitlines()[0])["可引用历史"]

def main(out):
    v4=dataset("V4")
    a=dataset("A")
    target=out/"M"
    target.mkdir()
    receipt=read(v4.parent/"verified.json")
    for d in [a,v4]:
        for k,h in receipt[d.name]["hashes"].items():
            assert sha(d/k)==h
    v={x["id"]:x for x in rows(v4/"train.jsonl")}
    current=rows(a/"train.jsonl")
    approved=B/"reliable128_20261221_r1/final01"
    original=rows(approved/"fit.jsonl")
    review=rows(approved/"delivery.jsonl")
    output=[]
    audit=[]
    for i,(item,x,z) in enumerate(zip(current,original,review,strict=True),1):
        assert i==z["i"] and z["verified_step"]
        t=v[item["id"]]
        assert x["id"]==item["id"]==t["id"]
        assert item["content"]==z["R"]==x["content"] and item["target"]==encode(z["R"])+[151645]
        row=dict(t,content=item["content"],target=item["target"])
        assert row["prompt"]==prompt(row["public"])
        selected=[]
        if z["old"]:
            selected=[h for h in history(x) if h.startswith("["+z["old"]+"]")]
            assert selected and all(h in history(row) for h in selected)
        if row["prediction"]!=x["prediction"]:
            assert i in (12,128)
            assert x["prediction"]=="Conceptual Gap" and row["prediction"]=="Recall Failure"
        audit.append(dict(i=i,id=t["id"],evidence=selected,weak=z["weak_label"],before=x["prediction"],
              retain=item["prediction"],prediction=row["prediction"],review=z["status"],text=z["R"]))
        output.append(row)
    assert len(output)==128 and sum(bool(x["evidence"]) for x in audit)==118
    assert len({t["id"] for t in output})==128
    dev=rows(v4/"dev.jsonl")
    assert not set(t["id"] for t in output) & set(t["id"] for t in dev)
    save(out/"review.jsonl",audit)
    save(target/"train.jsonl",output)
    save(target/"dev.jsonl",dev)
    save(target/"check.jsonl",output+rows(v4/"check.jsonl")[420:])
    assert sha(target/"dev.jsonl")==sha(v4/"dev.jsonl")
    info=dict(pin=V4_SHA,n_train=128,n_dev=140,tokens=sum(len(t["target"]) for t in output),
          q=[57,92],matched=118,changed=[t["i"] for t in audit if t["before"]!=t["prediction"]],
          weak=[t["i"] for t in audit if t["weak"]],source=sha(Path(__file__)),
          hashes={f:sha(target/f) for f in ["train.jsonl","dev.jsonl","check.jsonl"]})
    assert info["tokens"]==20067
    print(info)
    dump(out/"verified.json",{"M":info})
if __name__=="__main__":
    main(Path(sys.argv[1]))
