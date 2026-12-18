"""Lock the extractor before showing any held stems to the reviewer."""
from collections import Counter
from .common import data,lines,dump,checked,KNOWN
from .structure import extract
from .equations import anchor_check,certify

def run(out,inventory):
    items={x["q"]:x for x in data.read_jsonl(checked(inventory,"items.jsonl"))}
    dump(out/"anchor_certificates.json",anchor_check(items))
    rows=[]
    for q,r in items.items():
        a=extract(r["body"])
        rows.append(dict(q=q,template=r["template"],split=r["split"],**a.record()))
    lines(out/"fields.jsonl",rows)
    lines(out/"audit_only_certificates.jsonl",[dict(q=r["q"],**v) for r in items.values() if (v:=certify(r["body"]))])
    lines(out/"anchors.jsonl",[r for r in rows if r["q"] in KNOWN])
    review=data.read_jsonl(checked(inventory,"review.jsonl"))
    assert len(review)==60
    info=dict(items=len(rows),inventory=data.digest(checked(inventory,"items.jsonl")),review=data.digest(checked(inventory,"review.jsonl")),
              codes={s:data.digest(out/"code"/(s+".py")) for s in ["structure","common","equations"]},
              coverage=Counter(f for r in rows for f in r["families"]),
              any=sum(bool(r["families"]) for r in rows))
    dump(out/"lock.json",info)
    print(info)
