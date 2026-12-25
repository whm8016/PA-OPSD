"""Offline inspection of CE-vs-KL on real edits. Hold the public prefix fixed when comparing target choices."""
from collections import Counter
import math,statistics,sys
from . import R,ARMS,read,rows,sha,lines,dump,hidden

def possible_ce(a,b,d):
    """Range for 1-p_ce(new)+p_ce(old), if each logit can differ by d from the KL pass.

    Use monotonicity with respect to new/old logits. For the rest only the denominator
    varies, so both ends come from putting all remaining logit changes at one extreme.
    """
    assert 0<=a<=1 and 0<=b<=1 and a+b<=1.00005 and d>=0
    r=max(0.,1.-a-b)
    hi=math.exp(d);lo=1/hi
    def evaluate(x,y,z):
        return 1-(x-y)/(x+y+z)
    vals=[evaluate(a*x,b*y,r*z) for x,y in ((hi,lo),(lo,hi)) for z in (lo,hi)]
    return min(vals),max(vals)

def forces(ce,kl,d=None):
    """Per person, omit factor 1/4. A positive sign increases z(new) minus z(old)."""
    assert ce["accepted"] and kl["accepted"] and ce["binding"]==kl["binding"]
    assert all(ce[k]==kl[k] for k in ("new","old","cut","ce_length","target"))
    n=ce["ce_length"]
    assert n>0
    a,b=ce["student_new"],ce["student_old"]
    u=1-a+b
    v=kl["kl_local"]
    gap=max(1e-5,kl["observer_gap"])
    m=(u/n+v)/2
    lo,hi=possible_ce(a,b,d or 0.)
    # This is a diagnostic sensitivity interval, not a confidence interval.
    # Allow 1e-4 on each of the two logit-derived contrasts for float arithmetic.
    pad=max(1e-4,gap)
    L,H=((lo-pad)/n+v-pad)/2, ((hi+pad)/n+v+pad)/2
    assert L<=m<=H
    return dict(ce=u/n,kl=v,mix=m,mix_first=(u+v)/2,ce_length=n,
        cutoff=(-v/(u/n-v) if v<0 else 0.),lo=L,hi=H,
        reverse_kl=v<-gap,reverse_mix=H<0,positive_mix=L>0,uncertain_mix=L<=0<=H,
        spread=d or 0.)

def report(items):
    n=len(items)
    count=lambda k:sum(z[k] for z in items)
    return dict(n=n,quote=count("in_quote"),kl_negative=count("reverse_kl"),
        mix_negative=count("reverse_mix"),mix_positive=count("positive_mix"),mix_undecided=count("uncertain_mix"),
        first_only_negative=sum(z["mix_first"]<-1e-4 for z in items),
        median_length=statistics.median(z["ce_length"] for z in items) if n else None,
        feedback_up=sum(z["shift"]>1e-5 for z in items),still_old=sum(z["margin"]<-1e-5 for z in items),
        p_logit_limit=max((z["spread"] for z in items),default=0.),
        types=dict(Counter(z["kind"] for z in items)))

def analyze(dest,paired,audit):
    j=R/paired
    v=read(j/"verified.json")
    demo=R/audit
    aa=read(demo/"verified.json")
    assert aa["raw"]==sha(demo/"targets.jsonl") and aa["audit"]==sha(R/aa["source"]/"lock.json")
    base=rows(demo/"targets.jsonl")
    by={k:rows(j/(k+"_fit.jsonl")) for k in ARMS}
    technical=v["technical"]; n=4 if technical else 128
    assert len(base)==128 and all(len(ls)==n for ls in by.values())
    result={};trial=[]
    for file in v["labels"]:
        job=R/file
        s=read(job/"verified.json")
        branch=s["key"]
        assert sha(job/"verified.json")==v["input"][branch] and s["smoke"]==technical
        assert s["detail"]==sha(job/"detail.jsonl")
        assert sha(job/"result/rollouts.jsonl")==read(job/"returned.json")["files"]["result/rollouts.jsonl"]
        detail=rows(job/"detail.jsonl")
        roll=rows(job/"result/rollouts.jsonl")
        used=[];edits=[];skipped=[]
        for i,(x,t,z) in enumerate(zip(by[branch],detail,roll,strict=True)):
            assert i==x["i"]==z["i"]==t["i"]==base[i]["i"]
            assert x["id"]==z["id"]==base[i]["id"] and all(x[k]==t[k] for k in t)
            if not x["accepted"]:
                if x["ce"]:
                    assert x["ce"]==base[i]["ntokens"]
                    used.append(base[i])
                else:skipped.append(i)
                continue
            assert x["ce_length"]==len(z["gold"])-z["k"]
            old,new=z["tokens"][z["k"]],z["gold"][z["k"]]
            assert (old,new)==(x["old"],x["new"])
            assert all(math.isclose(math.exp(score),x[key],abs_tol=1e-12)
                for key,score in zip(("student_new","student_old"),z["student"],strict=True))
            assert x["same_prefix_max"]==z.get("same_prefix_bf16_max_diff")
            assert abs(x["kl_local"]-(math.exp(z["teacher_feedback"][0])-math.exp(z["teacher_feedback"][1])
                -x["student_new"]+x["student_old"]))<1e-10
            assert abs(abs(x["kl_local"]-x["direction"])-x["observer_gap"])<1e-12
            matched=i<4
            ce,kl=(by["ce"][i],by["kl"][i]) if matched else (x,x)
            if matched and branch=="mix":
                for a in ("ce","kl"):
                    pure=rows(R/next(f for f in v["labels"] if f.startswith(a+"_"))/"result/rollouts.jsonl")[i]
                    assert z["prompt"]==pure["prompt"] and z["teacher"]==pure["teacher"]
                    assert z["gold"]==pure["gold"] and z["kl_path"]==pure["kl_path"]
                    assert z[a]["raw"]==pure[a]["raw"] and z[a]["gradient"]==[r*.5 for r in pure[a]["gradient"]]
            obs=forces(ce,kl,None if matched else x["same_prefix_max"])
            g=dict(branch=branch,i=i,q=x["q"],k=x["cut"],a=new,b=old,shift=x["teacher_gain"],
                margin=x["margin"],kind=x["kind"],in_quote=x["changed_in_quote"],paired_first=matched,
                old=x["old_piece"],new=x["new_piece"],**obs)
            edits.append(g);trial.append(g)
        assert len(used)+len(skipped)+len(edits)==n
        cs=sum(x["ce"] for x in by[branch]);ks=sum(x["kl"] for x in by[branch])
        def stat(mask):
            selected=[z for z in used if mask(z)]
            return dict(n=len(selected),indices=[z["i"] for z in selected],tokens=sum(z["ntokens"] for z in selected))
        masks={k:stat(lambda u:u[k]) for k in ("error","direct","unsupported","flip","process","transfer","prior","uncertain","progress")}
        masks["any"]=stat(lambda x:x["error"] or x["direct"] or x["unsupported"])
        masks["clean"]=stat(lambda x:x["progress"] and not x["unsupported"])
        assert sum(x["ntokens"] for x in used)==cs-s["edited_ce"]
        result[branch]=dict(fit=n,ce_tokens=cs,kl_tokens=ks,edited_ce=s["edited_ce"],edited_kl=s["edited_kl"],
            main=report(edits),fallback_only_kl=len(skipped),fallback_ce=len(used),exposures=masks,
            inside=report([z for z in edits if z["in_quote"]]),outside=report([z for z in edits if not z["in_quote"]]))
    assert set(result)==set(ARMS)
    first=[t for t in trial if t["paired_first"] and t["branch"]=="mix"]
    for g,x in zip(first,v["first_grad"],strict=True):
        assert g["i"]==x["i"] and abs(g["mix"]/4-x["mix_direct"])<1e-10
    dest.mkdir()
    lines(dest/"edits.jsonl",trial)
    dump(dest/"verified.json",dict(technical=technical,exposure=result,events=sha(dest/"edits.jsonl"),
        paired=paired,demo=audit,bindings={a:sha(R/a/"verified.json") for a in [paired,audit]},
        inputs={k:sha(j/(k+"_fit.jsonl")) for k in ARMS},api=0,gpu=0,steps=0))
    print({a:b["main"] for a,b in result.items()})

if __name__=="__main__":
    hidden()
    tag,paired,audit=sys.argv[1:]
    analyze(R/tag,paired,audit)
