"""Question-only design audit. Do not use the learners' response labels."""
from collections import defaultdict, Counter
from itertools import combinations
import numpy as np
from .io import use, rows, lines, write, sha

# One possible solution path. Explicit quotient, sum of parts, need larger amount.
# 334 requires both values, so the larger quantity must be obtained as well.
PLAN = {
    "2293": (1,1,1), "2294": (1,1,0), "2423": (1,1,1), "2433": (1,1,0),
    "2679": (1,1,0), "334": (0,1,1), "915": (0,1,0), "924": (0,1,0),
    "1176": (0,1,1)
}

def run(out):
    src={k:use("inventory01",k+".jsonl") for k in ("items","samples","events")}
    items={r["q"]:r for r in rows(src["items"])}
    groups=defaultdict(list)
    for q,r in items.items():
        # Preserve types and answer options. Remove only the ID.
        groups[r["raw"].split("\n",1)[1].split("\n知识点:")[0]].append(q)
    matches=[]
    for text,qs in groups.items():
        for q,r in combinations(qs,2):
            a,b=(set(items[x]["tags"]) for x in (q,r))
            matches.append(dict(q=q,r=r,text=text,tags=[sorted(a),sorted(b)],same=a==b,overlap=sorted(a&b)))
    lines(out/"matches.jsonl",matches)
    assert any({t["q"],t["r"]}=={"2294","2433"} and not t["overlap"] for t in matches)
    people=rows(src["samples"])
    history=defaultdict(list)
    for e in rows(src["events"]):
        if e["q"] in PLAN:history[e["u"]].append(e)
    def rank(qs):
        if not qs:return 0
        return int(np.linalg.matrix_rank([PLAN[q] for q in sorted(qs)]))
    cases=[]
    for p in people:
        ev=[e for e in history[p["u"]] if e["t"]<p["time"] and e["q"]!=p["current"]]
        cases.append(dict(u=p["u"],current=p["current"],events=ev,rank=rank({e["q"] for e in ev})))
    lines(out/"samples.jsonl",cases)
    lines(out/"matrix.jsonl",[dict(q=q,body=items[q]["body"],candidate=val) for q,val in PLAN.items()])
    core=[q for q,v in PLAN.items() if v[0]]
    assert rank(core)==2 and rank(PLAN)==3
    summary=dict(input={k:sha(f) for k,f in src.items()},n=len(items),duplicate_groups=sum(len(v)>1 for v in groups.values()),
        pairs=len(matches),different=sum(not m["same"] for m in matches),disjoint=sum(not m["overlap"] for m in matches),
        core=core,core_rank=rank(core),expanded_rank=rank(PLAN),hist_ranks=Counter(c["rank"] for c in cases),
        q2679=Counter(c["rank"] for c in cases if c["current"]=="2679"))
    write(out/"summary.json",summary)
    print(summary)
