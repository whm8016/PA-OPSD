"""Verify each token log probability and compute paired, per-person diagnostics."""
from collections import defaultdict
import math
from statistics import mean


def get_values(x,measurement):
    assert x["id"]==measurement["id"]
    values={}
    it=iter(measurement["results"])
    for g in ("orig","swap"):
        if not x[g]:
            continue
        v={"pick":{"yes":{},"no":{}},"judge":{}}
        values[g]=v
        for i,q in enumerate(x[g]["queries"]):
            obs=next(it)
            assert obs["index"]==i and obs["group"]==g
            lp=obs["logp"]
            if q["task"]=="pick":
                assert len(lp)==len(q["target"]) and all(math.isfinite(a) and a<=0 for a in lp)
                m=math.prod(math.exp(t) for t in lp)
                assert math.isclose(obs["p"],m,rel_tol=1e-9,abs_tol=1e-24)
                v["pick"][q["key"]][q["num"]]=m
            else:
                assert set(lp)==set(obs["p"])==set(q["options"])
                p={k:math.exp(u) for k,u in lp.items()}
                assert all(math.isfinite(u) and u<=0 for u in lp.values()) and sum(p.values())<=1.00001
                assert all(math.isclose(p[k],v,rel_tol=1e-9) for k,v in obs["p"].items())
                if q["task"]=="judge":
                    v["judge"][q["num"]]=p
                else:
                    assert q["task"]=="time" and g=="orig"
                    v["time"]=p
        assert set(v["judge"])==set(v["pick"]["yes"])==set(v["pick"]["no"])
        assert all(math.fsum(a.values())<=1.00001 for a in v["pick"].values())
    assert next(it,None) is None
    return values


def at(v,good,bad):
    assert not set(good)&set(bad)
    sel=v["pick"]
    judge=v["judge"]
    def total(prompt,nums):
        return math.fsum(sel[prompt][j] for j in nums)
    y,n=total("yes",good),total("no",bad)
    yn,ny=total("yes",bad),total("no",good)
    vals=dict(pick_good=y,pick_bad=n,pick_incorrect=(yn+ny)/2,pick_gap=(y+n-yn-ny)/2)
    if good and bad:
        vals["pick_strict"]=int(y>yn and n>ny)
        a=mean(judge[j]["yes"]-judge[j]["no"] for j in good)
        b=mean(judge[j]["no"]-judge[j]["yes"] for j in bad)
        vals.update(judge_gap=(a+b)/2,judge_strict=int(a>0 and b>0))
    if good or bad:
        nids=len(good)+len(bad)
        ok=sum(judge[j]["yes"]>judge[j]["no"] for j in good)+sum(judge[j]["no"]>judge[j]["yes"] for j in bad)
        total_cert=sum(judge[j]["yes"]+judge[j]["no"] for j in good+bad)
        vals.update(judge_yes_no_hit=ok/nids,judge_mass=total_cert/nids,
                    judge_neutral=mean(judge[j]["neutral"] for j in good+bad))
    return vals


def one(x,measurement,key):
    vals=get_values(x,measurement)
    good,bad=([h["num"] for h in x["visible"] if h["correct"]==mode] for mode in (True,False))
    assert bool(good and bad)==x["mixed"]
    all_readings=at(vals["orig"],good,bad)
    all_readings.update(vals["orig"]["time"])
    swap=None
    if x["swap"]:
        a,b=x["swap"]["nums"]
        assert a in good and b in bad
        first=at(vals["orig"],[a],[b])
        second=at(vals["swap"],[b],[a])
        swap={}
        for prefix in ("pick","judge"):
            fn=prefix+"_gap"
            strict=prefix+"_strict"
            swap[prefix+"_natural"]=first[fn]
            swap[prefix+"_swapped"]=second[fn]
            swap[prefix+"_average"]=(first[fn]+second[fn])/2
            swap[prefix+"_strict_both"]=int(first[strict] and second[strict])
            swap[prefix+"_natural_hit"]=first[strict]
            swap[prefix+"_swapped_hit"]=second[strict]
    return dict(id=x["id"],qid=x["qid"],arm=key,mixed=x["mixed"],good=good,bad=bad,
                actual=all_readings,swap=swap,values=vals)


def stats(bucket):
    d=defaultdict(list)
    for row in bucket:
        for k,v in row.items():
            d[k].append(v)
    return {k:dict(n=len(nums),mean=mean(nums)) for k,nums in d.items()}


def summarize(data,measured,key):
    people=[one(x,y,key) for x,y in zip(data,measured,strict=True)]
    info=dict(n=len(people),all=stats(r["actual"] for r in people),
              mixed=stats(r["actual"] for r in people if r["mixed"]),
              swap=stats(r["swap"] for r in people if r["swap"]))
    return info,people
