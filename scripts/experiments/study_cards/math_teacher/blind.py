"""Group only identical drafts with the same observed facts for all cited items."""
import hashlib
import json
import random
import re
from . import PRIOR,ROOT,SEED
from .ship import pin
from ...tutor_repair.task import add, read, write, rows, digest


def key(q, body, results):
    cited = sorted(k for k in set(re.findall(r"\[(\d+)\]",body)) if k!=q)
    sign={k:results.get(k) for k in cited}
    # Without an explicit item number, do not coalesce distinct public histories.
    if not cited:
        sign=results
    return json.dumps([q,body,sign],ensure_ascii=False,sort_keys=True)


def run(out, *checks):
    reviewed = {}
    for r in rows(PRIOR/"reading01/paired.jsonl"):
        identity = key(r["q"],r["draft"],r["results"])
        reviewed.setdefault(identity,set()).add(r["reader_bits"])
    papers = {}
    for check in checks:
        for r in rows(pin(check,"paired.jsonl")):
            identity = key(r["q"],r["content"],r["results"])
            papers.setdefault(identity,[]).append(r)
    order = sorted(papers)
    random.Random(SEED).shuffle(order)
    catalog = []
    for j,k in enumerate(order,1):
        q,body,sign=json.loads(k)
        rows_here=papers[k]
        catalog.append(dict(num=j,q=q,draft=body,visible=sign,ended=all(x["ended"] for x in rows_here)))
        add(out/"paper.jsonl",catalog[-1])
        add(out/"key.jsonl",dict(num=j,links=[{k:x[k] for k in ("i","order","arm","ended")} for x in rows_here],
                                old=sorted(reviewed.get(k,[]))))
    write(out/"receipt.json",dict(n=sum(len(x) for x in papers.values()),unique=len(order),cases=list(checks),
                    labels=digest(out/"paper.jsonl"),mapping=digest(out/"key.jsonl")))
    print("drafts",sum(len(x) for x in papers.values()),"review",len(order))
