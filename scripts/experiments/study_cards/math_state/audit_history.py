"""Independent full-index clock checks and reconstruction of the paired timing example."""
from collections import Counter,defaultdict
from math import isclose
import numpy as np
from . import BASE
from .common import checked,public,data,lines,dump,fields,MONTHS,packet
from .state import event,build,valid

def pairs(seq):
    first={}
    for j,z in enumerate(seq):
        first.setdefault(z["qid"],j)
    if "1101" not in first:return
    t=first["1101"]
    w=seq[t]
    old={e["qid"]:(j,e) for j,e in enumerate(seq[:t]) if e["date"]<w["date"]}
    if "2277" not in old or "1104" not in old:return
    (j,a),(k,b)=[old[x] for x in ("2277","1104")]
    if a["date"]!=b["date"]:return
    return dict(p2277=j+1,p1104=k+1,p1101=t+1,days=(w["date"]-a["date"]).total_seconds()/86400,
        transfer=a["result"]=="正确",out=b["result"]=="正确",target=w["result"]=="正确")

def run(out,history,fit,inventory):
    samples=public()
    rows=data.read_jsonl(checked(history,"samples.jsonl"))
    prefix=data.read_jsonl(checked(history,"prefix.jsonl"))
    labels=data.read_jsonl(checked(history,"outcomes.jsonl"))
    items={x["q"]:x for x in data.read_jsonl(checked(inventory,"items.jsonl"))}
    cls=data.read_json(checked(history,"clusters.json"))
    X=np.load(checked(history,"features.npy"))
    seq=[[fields(t) for t in h] for p,c,h in samples]
    matches=[dict(student=j,**z) for j,s in enumerate(seq,1) if (z:=pairs(s))]
    assert len(matches)==60 and sum(r["days"]>=7 for r in matches)==36
    lines(out/"1101.jsonl",matches)
    tab=Counter((r["transfer"],r["out"]) for r in matches)
    hits=Counter((r["transfer"],r["out"]) for r in matches if r["target"])
    assert tab=={(True,True):40,(True,False):7,(False,True):5,(False,False):8}
    assert hits=={(True,True):32,(True,False):4,(False,True):5,(False,False):5}
    validate=[]
    for i,(r,p,y) in enumerate(zip(rows,prefix,labels,strict=True)):
        a,b=r["student"]-1,r["pos"]-1
        events=seq[a]
        now=events[b]
        assert not any(x["qid"]==now["qid"] for x in events[:b])
        assert now["qid"]==r["q"]==y["q"] and r["date"]==now["date"].isoformat()
        assert y["y"]==int(now["result"]=="正确") and r["index"]==p["index"]==y["index"]==i
        js=[j for j,x in enumerate(events[:b]) if x["date"]<now["date"] and x["qid"]!=now["qid"]]
        assert [j+1 for j in js]==p["positions"] and [cls[events[j]["qid"]]["fold"] for j in js]==p["by_fold"]
        assert items[r["q"]]["group"]!="other"
        for d in r["detail"]:
            x=events[d["pos"]-1]
            assert d["pos"]-1 in js and d["q"]==x["qid"] and int(x["result"]=="正确")==d["ok"]
            assert d["days"]>0 and x["date"]<now["date"]
        if i%97==0:
            raw=samples[a][2]
            past=[event(text,j+1) for j,text in enumerate(raw[:b])]
            altered=raw[b].split("\n结果:")[0]+"\n结果: 未知"
            target=event(altered,b+1,True)
            for k in range(6):
                allowed=valid(target,past)
                if k and r["fold"]!=k-1:allowed=[s for s in allowed if cls[s.q]["fold"]!=k-1]
                rec=build(target,allowed,check=True)
                actual=rec["hist"]+rec["structure"]+rec["counts"]+rec["smooth"]+rec["recent"]
                assert np.allclose(X[i,k],actual)
            validate.append(i)
    cells=data.read_jsonl(checked(fit,"samples.jsonl"))
    seen=[]
    trained={}
    for cell in cells:
        group=cell["feature_variant"]-1
        tr=cell["train"]
        te=cell["test"]
        assert max(rows[j]["month"] for j in tr)<min(rows[j]["month"] for j in te)
        for name in ("q","template","cluster","student","id"):
            assert not {rows[j][name] for j in tr}&{rows[j][name] for j in te}
        assert all(rows[j]["fold"]==group for j in te) and all(rows[j]["fold"]!=group for j in tr)
        # Every held group is excluded from the prefixes in this feature slice.
        if group not in trained:
            trained[group]=[set(cls[seq[r["student"]-1][j-1]["qid"]]["fold"] for j,g in zip(p["positions"],p["by_fold"]) if g!=group)
                            for r,p in zip(rows,prefix,strict=True)]
        assert not any(group in trained[group][j] for j in tr)
        seen.extend(te)
    assert sorted(seen)==[r["index"] for r in rows if r["month"] in MONTHS]
    stats=dict(n=len(rows),test=len(seen),cells=len(cells),empty=sum(r["no_history"] for r in rows if r["month"] in MONTHS),
        ties=sum(r["ties"] for r in rows if r["month"] in MONTHS),replays=len(validate)*6,
        transfer=[dict(both=list(k),correct=hits[k],n=n) for k,n in tab.items()],
        paired_days=[sum(r["days"]>=n for r in matches) for n in (1,7)],api=0)
    dump(out/"samples.json",dict(source=history,fit=fit,replayed=validate,verified=seen))
    dump(out/"report.json",stats)
    print(stats)
