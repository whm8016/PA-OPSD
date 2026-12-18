"""Integrity and reproducibility checks before revealing paired groups."""
import re
from collections import defaultdict
from . import ROOT
from .ship import pin
from .deduplicate import load_scores
from ...tutor_repair.task import read,rows,write,add,digest


def run(out, name, labels):
    info=read(pin(name,"info.json"))
    assert info["policy"]==digest(ROOT/"读稿说明.md")
    parent=info["source"]
    docs=rows(pin(parent,"paper.jsonl"))
    mapping=rows(pin(parent,"key.jsonl"))
    judge=load_scores(name+"@"+labels)+rows(pin(name,"reuse.jsonl"))
    judge.sort(key=lambda r:r["num"])
    assert len(judge)==len(docs)==len(mapping)==info["unread"]+info["reused"]
    similar=defaultdict(list)
    mismatch=[]
    old=0
    for r,doc,k in zip(judge,docs,mapping,strict=True):
        assert r["num"]==k["num"] and all(r[a]==v for a,v in doc.items())
        assert r["ended"] or r["bits"][-1]=="0"
        if k["old"]:
            old+=1
            if r["bits"] not in k["old"]:
                mismatch.append([r["num"],r["bits"],k["old"]])
        assert all(t["ended"]==r["ended"] for t in k["links"])
        body=re.sub(r'[\s，。、,.“”‘’？！!?：:]+|做[对错]了',"",r["draft"])
        similar[(r["q"],body)].append([r["num"],r["bits"],r["action"]])
        add(out/"complete.jsonl",r)
    candidates=[s for s in similar.values() if len({(t[1],t[2]) for t in s})>1]
    # Neutralising 做对了/做错了 can collapse true and false reports into one text.
    # Keep every mismatch and permit only an independently reconstructed fact bit.
    exceptions=[]; problems=[]
    for group in candidates:
        if len({(bits[:2]+bits[3:],action) for _,bits,action in group})!=1:
            problems.append(group)
            continue
        def correct(n):
            doc=judge[n-1]
            assert n==doc["num"]
            match=re.search(r"\[(\d+)\][^。！？]{0,6}?你做([对错])了",doc["draft"])
            if match:
                item,statement=match.groups()
            else:
                reverse=re.search(r"你之前做([对错])了\[(\d+)\]",doc["draft"])
                if not reverse:return None
                statement,item=reverse.groups()
            if doc["visible"].get(item) not in (0,1):return None
            return str(int((statement=="对")==bool(doc["visible"][item])))
        if all(correct(n)==bits[2] for n,bits,_ in group):exceptions.append(group)
        else:problems.append(group)
    write(out/"opposite_reports.json",exceptions)
    result=dict(parent=parent,labels=digest(ROOT/labels),total=len(judge),old=old,previous_diff=mismatch,similar_diff=problems)
    write(out/"check.json",result)
    print(result)
