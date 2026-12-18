"""Reuse already judged exact text only after matching all relevant historical facts."""
from collections import Counter
from . import ROOT
from .ship import pin
from .blind import key
from ...tutor_repair.task import read,rows,write,add,digest


def load_scores(spec):
    folder,label=spec.split("@")
    if label=="stored":
        return rows(pin(folder,"complete.jsonl"))
    cards=rows(pin(folder,"paper.jsonl"))
    records=[]
    with (ROOT/label).open(encoding="utf8") as fp:
        for r,s in zip(cards,fp,strict=True):
            num,bits,action,why=s.strip().split(maxsplit=3)
            assert int(num)==r["num"] and len(bits)==6 and not set(bits)-{"0","1"}
            records.append(dict(**r,bits=bits,action=action,why=why))
    return records


def run(out,paper,*prior):
    lookup={}
    manifest={}
    for spec in prior:
        folder,label=spec.split("@")
        manifest[spec]=digest(ROOT/folder/"complete.jsonl") if label=="stored" else digest(ROOT/label)
        for row in load_scores(spec):
            s=key(row["q"],row["draft"],row["visible"]),row["ended"]
            if s in lookup:
                assert all(lookup[s][k]==row[k] for k in ("bits","action","why"))
            lookup[s]=row
    all_docs=rows(pin(paper,"paper.jsonl"))
    unused=[]
    (out/"reuse.jsonl").touch(exist_ok=False)
    (out/"paper.jsonl").touch(exist_ok=False)
    for x in all_docs:
        s=key(x["q"],x["draft"],x["visible"]),x["ended"]
        if s in lookup:
            origin=lookup[s]
            add(out/"reuse.jsonl",dict(**x,**{k:origin[k] for k in ("bits","action","why")}))
        else:
            unused.append(x["num"])
            add(out/"paper.jsonl",x)
    info=dict(source=paper,previous=manifest,reused=len(all_docs)-len(unused),unread=len(unused),
              policy=digest(ROOT/"读稿说明.md"))
    write(out/"info.json",info)
    print(info["reused"], info["unread"])
