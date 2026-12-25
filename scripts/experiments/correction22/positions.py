"""Audit direct logit gradients *after* actual loss reduction. No parameter influence estimate."""
from pathlib import Path
import math, statistics, sys, re
from . import R, SRC, ARMS, read, rows, dump, sha, hidden, lines
from .account import positional
from .retained import decisions
from .replay_math import anchor


def scalar(piece):
    """Recover the exact supervised block and tie row norms to the whole recorded logit norm."""
    k=piece["cut"];g=piece["gradient"]
    assert k==piece["masked"] and piece["shape"]==[len(g),152064] and len(g)==k+piece["count"]
    assert all(x==0 for x in g[:k]) and all(math.isfinite(x) and x>0 for x in g[k:])
    s=math.fsum(z*z for z in g[k:])
    error=abs(math.sqrt(s)/piece["logit_norm"]-1)
    assert error<5e-6 and math.isclose(g[k],piece["at_cut"],rel_tol=5e-6)
    return dict(k=k,n=len(g)-k,first=g[k],norm=math.sqrt(s),squared=s,
                linear=math.fsum(g),loss=piece["loss"],multiplier=piece["weights"]/(4*piece["count"]),error=error)


def concentration(group):
    assert group
    used=[z for z in group if z["accepted"]]
    rest=[z for z in group if not z["accepted"]]
    assert used and rest
    def ratio(ls,key):
        return math.fsum(z[key] for z in ls)/math.fsum(z[key] for z in group)
    def top(z):return z["squared"]
    largest=sorted(used,key=top,reverse=True)[:3]
    by_batch=[]
    for j in sorted({z["batch"] for z in group}):
        b=[z for z in group if z["batch"]==j]
        if not any(x["accepted"] for x in b):continue
        by_batch.append(sum(x["squared"] for x in b if x["accepted"])/sum(x["squared"] for x in b))
    return dict(all_n=sum(x["n"] for x in group),people=len(group),edited_n=sum(x["n"] for x in used),
       accepted=len(used),median_edit=statistics.median(x["n"] for x in used),
       median_backup=statistics.median(x["n"] for x in rest),batches_with_edits=len(by_batch),
       median_batch=statistics.median(by_batch),largest=[z["i"]+1 for z in largest],
       top3=ratio(largest,"squared"),math=ratio([z for z in used if z["kind"]=="数学"],"squared"),
       max_error=max(z["error"] for z in group),
       **{k:ratio(used,k) for k in ("linear","squared","loss","n")})


def paired(c,k):
    assert (c["batch"],c["i"],c["k"])==(k["batch"],k["i"],k["k"])
    assert k["n"]==1 and c["accepted"] and k["accepted"] and c["n"]>0
    assert math.isclose(k["multiplier"]/c["multiplier"],c["n"],rel_tol=1e-8)
    ratio=k["first"]/c["first"]
    return dict(i=c["i"],step=c["batch"],length=c["n"],ce_first=c["first"],ce_all=c["norm"],
                kl=k["first"],first_ratio=ratio,whole_ratio=k["first"]/c["norm"],
                equal_position_ratio=ratio/c["n"])


def describe(pairs):
    assert pairs
    def one(k):
        a=[e[k] for e in pairs]
        return dict(n=len(a),minimum=min(a),maximum=max(a),median=statistics.median(a),
                    above=sum(v>1 for v in a),below=sum(v<1 for v in a))
    return {k:one(k) for k in ("length","first_ratio","whole_ratio","equal_position_ratio")}


def analyze(tag):
    assert re.fullmatch(r"positions\d+",tag)
    dest=R/tag;dest.mkdir()
    receipt=R/"accounting01"
    info=read(receipt/"verified.json")
    assert not info["technical"] and info["code"]==sha(SRC/"account.py")
    files=[Path(__file__),receipt/"verified.json",SRC/"account.py",SRC/"learn.py",SRC/"loss.py"]
    edits={(z["arm"],z["i"]):z for z in decisions(files)}
    assert len(edits)==48
    signals={}
    for a in ARMS:
        job=R/(a+"_fit02")
        assert info["jobs"][job.name]==sha(job/"verified.json")
        for name in ("learn.py","loss.py"):
            assert sha(job/"payload"/name)==sha(SRC/name)
        peers=receipt/(a+"_people.jsonl")
        assert info["files"][peers.name]==sha(peers)
        files.append(peers)
        x=rows(job/"result/rollouts.jsonl")
        assert len(x)==128
        for i,(r,p) in enumerate(zip(x,rows(peers),strict=True)):
            assert positional(r,a)==p and r["step"]==i//4+1 and i==r["i"]
            z=edits.get((a,i))
            assert bool(z)==r["accepted"]
            for field in ("ce","kl"):
                if not r[field]:
                    assert p[field]["active"]==0
                    continue
                v=scalar(r[field])
                assert v["n"]==p[field]["nonzero"]==p[field]["active"] and v["k"]==r["k"]
                assert v["multiplier"]==p[field]["multiplier"] and r[field]["first_index"]==r["student_index"]
                signals[a,field,i]=dict(arm=a,field=field,i=i,batch=r["step"],accepted=bool(z),
                    kind=z["kind"] if z else None,**v)
    summary={}
    for a,f in (("ce","ce"),("mix","ce"),("mix","kl"),("kl","kl")):
        group=[signals[a,f,i] for i in range(128)]
        m=concentration(group)
        assert (m["all_n"],m["edited_n"])==(info["positions"][a][f],info["positions"][a]["edited_"+f])
        summary[a+"_"+f]=m
    pair=[]
    for (a,i),z in edits.items():
        if a!="mix":continue
        p=paired(signals[a,"ce",i],signals[a,"kl",i])
        assert p["length"]==z["ce"]
        pair.append(dict(**p,kind=z["kind"],q=z["q"],toward=z["toward"],old=z["old"],new=z["new"]))
    assert len(pair)==19
    table,_=anchor("live01")
    files.extend([R/"live01/table.jsonl",R/"live02/table.jsonl",SRC/"replay_math.py"])
    parts=[]
    for t,u in zip(table,rows(R/"kl_fit02/result/rollouts.jsonl"),strict=True):
        if not t.get("data"):continue
        for k in ("splice","local"):
            spot=t["data"][k]
            j=spot["k"]
            assert u["id"]==t["id"] and u["tokens"][j]==spot["old"]
            assert spot["covered"]==(u["k"]<=j<len(u["kl_path"]))
            g=u["kl"]["gradient"][j] if spot["covered"] else None
            assert (g is None or g>0) and spot["trained_with_reason"]==(u["accepted"] and g is not None)
            parts.append(dict(i=t["i"],q=t["q"],position=k,k=j,norm=g,covered=spot["covered"],
                              reason=spot["trained_with_reason"],accepted=u["accepted"]))
    assert len(parts)==44
    positions=[y for y in parts if y["position"]=="local"]
    assert sum(bool(z["norm"]) for z in positions)==19 and sum(z["reason"] for z in positions)==0
    hashed={}
    for name,data in [("people",list(signals.values())),("mix",pair),("locations",parts)]:
        path=dest/(name+".jsonl");lines(path,data);hashed[name]=sha(path)
    files.extend([R/a/"payload"/f for a in info["jobs"] for f in ("learn.py","loss.py")])
    meta=dict(people=128,events=len(signals),arms=summary,mixed=describe(pair),files=hashed,
       source={str(f):sha(f) for f in files},api=0,steps=0,forward=0,fit=0)
    dump(dest/"verified.json",meta)
    print(tag,meta["mixed"],summary)


if __name__=="__main__":
    hidden()
    analyze(*sys.argv[1:])
