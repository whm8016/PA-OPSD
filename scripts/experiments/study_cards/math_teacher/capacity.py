"""Count possible matched students using training prompts only. No targets, learning or verdicts."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from . import ROOT, DIR
from .ship import pin
from ..math_state.common import public, checked, template, TRAIN_HASH
from ..math_state.panel import origins, LINEAGE
from ..math_state.state import event, valid
from ...tutor_repair.task import add, rows, read, digest, split, q as qid, H, write

@lru_cache(maxsize=None)
def mark(stem):
    return template(stem.split(r"\square\div",1)[0])


def plan(group, allowed, labels):
    """One old item per current item, with optional exact diagnosis matching."""
    mapped=defaultdict(lambda: defaultdict(lambda: [[],[]]))
    for s in group:
        for prev in s["old"]:
            if allowed and not prev["eligible"]:
                continue
            cat=s["prediction"] if labels else "*"
            mapped[prev["q"]][cat][prev["ok"]].append(s["i"])
    candidates=[]
    for h, strata in mapped.items():
        matches=[]
        for cat, (neg,pos) in sorted(strata.items()):
            for a,b in zip(sorted(neg),sorted(pos)):
                matches.append(dict(no=a,yes=b,prediction=cat))
        if matches:
            candidates.append(dict(h=h,n=len(matches),pairs=matches))
    candidates.sort(key=lambda x:(-x["n"],int(x["h"])))
    return candidates


def get_panel():
    learners=public()
    parents,adapted=origins(learners)
    small={x["i"]:x for x in rows(pin("quote_panel02","rows.jsonl"))}
    idx={m["i"]:m for m in parents.values()}
    assert len(idx)==420 and len(adapted)==92 and len(small)==58
    exposure=set()
    source={}
    for gen in range(1,4):
        f=LINEAGE/f"fit01/result/live{gen}_examples.json"
        source[f.name]=digest(f)
        assert len(read(f))==48
        for x in read(f):
            r=idx[x["i"]]
            cur,card,_=split(r)
            assert x["id"]==r["id"] and x["prompt"]==r["prompt"]
            old={qid(v) for v in card[H]}
            assert x["h"] in old
            exposure.update(old|{qid(cur)})
    subset={v["q"] for v in small.values()}|{qid(t) for v in small.values() for t in v["visible"]}
    exposures=dict(adapted=sorted(exposure),panel=sorted(subset))
    pool=[]
    for i,(p,c,h) in enumerate(learners,1):
        z=parents[p["sample_id"]]
        assert split(z)[0]==c
        now=event(c,200,True)
        assert now.ok is None
        active=z["i"] in adapted
        if i in small:
            row=small[i]
            assert row["id"]==p["sample_id"] and row["source"]==c and row["live3"]==active
            assert row["prediction"]==z["prediction"]
            continue
        before=valid(now,[event(x,j) for j,x in enumerate(h,1)])
        assert all(t.date<now.date and t.q!=now.q for t in before)
        latest={t.q:t for t in before}
        pool.append(dict(i=i,q=now.q,prediction=z["prediction"],active=active,
                old=[dict(q=v.q,ok=v.ok,common=bool(v.tags&now.tags),pos=v.pos) for v in latest.values()]))
    assert len(pool)==362
    return pool,source,exposures


def run(out):
    p=checked("inventory01","items.jsonl")
    index={v["q"]:v["body"] for v in rows(p)}
    marks={k:mark(s) for k,s in index.items()}
    all_rows,src,exp=get_panel()
    write(out/"inputs.json",dict(plan=digest(ROOT/"可比样本盘点约定.md"),inventory=digest(p),
          panel=digest(pin("quote_panel02","rows.jsonl")),source=TRAIN_HASH,adaptation=src,
          exposure=exp,code={f:digest(DIR.parent/"math_state"/f) for f in ("panel.py","common.py","state.py")}))
    report={}
    for mode in ("live3","fresh"):
        exposed=set(exp["panel"])
        if mode=="live3":exposed.update(exp["adapted"])
        used={marks[v] for v in exposed}
        groups=defaultdict(list)
        people=q_ok=0
        for raw in all_rows:
            i,k=raw["i"],raw["q"]
            active=mode=="live3" and raw["active"]
            id_seen=k in exposed
            seen=marks[k] in used
            people+=not active
            q_ok+=not(active or id_seen)
            add(out/"samples.jsonl",dict(mode=mode,i=i,q=k,adapted=raw["active"],id_overlap=id_seen,template_overlap=seen))
            if active or seen or id_seen:continue
            s={**raw,"old":[dict(t,eligible=t["common"] and marks[t["q"]]!=marks[k] and marks[t["q"]] not in used)
                      for t in raw["old"]]}
            groups[k].append(s)
            add(out/"history.jsonl",dict(mode=mode,**s))
        stats={}
        for condition in ("wide","related","same_prediction"):
            people_in_pairs=set()
            selected={}
            for k,g in sorted(groups.items()):
                pairs=plan(g,condition!="wide",condition=="same_prediction")
                if not pairs:continue
                best=pairs[0]
                for m in best["pairs"]:
                    assert m["no"]!=m["yes"]
                    assert not {m["no"],m["yes"]}&people_in_pairs
                    people_in_pairs.update([m["no"],m["yes"]])
                add(out/"candidates.jsonl",dict(mode=mode,condition=condition,q=k,choices=pairs))
                selected[k]=dict(h=best["h"],n=best["n"])
            stats[condition]=dict(items=len(selected),templates=len({marks[k] for k in selected}),
                 pairs=len(people_in_pairs)//2,at_least_two=sum(int(z["n"]>=2) for z in selected.values()),best=selected)
        assert stats["wide"]["pairs"]>=stats["related"]["pairs"]>=stats["same_prediction"]["pairs"]
        report[mode]=dict(people=people,by_id=q_ok,by_template=sum(map(len,groups.values())),
                items=len(groups),templates=len({marks[k] for k in groups}),stats=stats)
        print(mode,people,q_ok,report[mode]["by_template"],len(groups),
              [(k,r["pairs"],r["items"],r["at_least_two"]) for k,r in stats.items()])
    write(out/"checks.json",dict(api=0,steps=0,n=420,mode=report))
