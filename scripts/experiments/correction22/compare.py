"""Separate deployed outputs, read-only behavior checks, changes in supervision, and official Content results."""
import math,sys,statistics
from collections import Counter
from pathlib import Path
import numpy as np
from . import R, P, DK, PREV, BASE, ARMS, read, rows, sha, lines, dump, hidden, qid, header
from .grade import fit_jobs, check, CFG
from .readback import recover
from ..tutor_loss20.report import matrix,describe,contrast,NAMES
from ..dk_teacher128.compare import bootstrap,ledger
from ..expert21 import engine

COMPARISONS=[("mix","ce"),("kl","ce"),("mix","kl")]
EXP=[("lesson","generic"),("generic","public"),("lesson","public")]
LOCAL=("error","progress","uncertain","direct","flip","process","elsewhere","unsupported","transfer","capped","empty")
FLAGS=("has_ref","outside","never","first_right","first_wrong","praise_wrong","says_right_on_wrong","truncated")
EPS=1e-5
def summary(values,tol=0):
    v=list(values)
    return dict(n=len(v),plus=sum(z>tol for z in v),minus=sum(z<-tol for z in v),equal=sum(abs(z)<=tol for z in v),
          mean=statistics.mean(v) if v else None)

def binary(a,b,k):
    assert len(a)==len(b)>0
    assert all((x["id"],x["qid"])==(y["id"],y["qid"]) for x,y in zip(a,b,strict=True))
    v=[int(x[k])-int(y[k]) for x,y in zip(a,b,strict=True)]
    return dict(**summary(v),count=sum(v),ci=bootstrap(v,[z["qid"] for z in a]))

def metrics(data,keys,pairs):
    raw=next(iter(data.values()))
    assert len({len(q) for q in data.values()})==1
    out=dict(n=len(raw),q=len({z["qid"] for z in raw}),arms={},comparisons={})
    if raw:
        for a,ls in data.items():
            out["arms"][a]={k:sum(int(x[k]) for x in ls) for k in keys}
        for a,b in pairs:
            out["comparisons"][a+"-"+b]={k:binary(data[a],data[b],k) for k in keys}
    return out

def evidence_groups():
    d=R/"cards03"
    cfg=read(d/"verified.json")
    assert sha(d/"dev.jsonl")==cfg["panel"]["dev"]["hash"]
    cards=rows(d/"dev.jsonl")
    assert len(cards)==140 and [x["q"] for x in cards]==[qid(x) for x in rows(P/"dev.jsonl")]
    related=cfg["overlap"]["whole"]
    overlap=set(related["template"]["dev"])|set(related["cluster"]["dev"])
    groups=dict(no_right=[c["none_right"] for c in cards],silent_card=[c["visible"]==0 for c in cards],
                mixed=[c["mixed"] for c in cards],all_right=[c["clear"] for c in cards],
                other_template=[c["i"] not in overlap for c in cards])
    assert [sum(v) for v in groups.values()]==[6,4,111,23,138]
    return groups

def local(folder,dest):
    meta=read(folder/"verified.json")
    by=recover(folder)
    exp=meta["mode"]=="exp"
    if exp:
        job=R/meta["labels"][0]
        route=rows(R/read(job/"verified.json")["source"]/"routing.jsonl")
        for a,ls in by.items():
            assert sha(job/"result"/(a+".jsonl"))==meta["answers"][a]
            for x,z in zip(ls,route,strict=True):
                assert x["id"]==z["id"] and x["i"]==z["i"] and x["image"]==z["image"]
                test=dict(state="flip",process="process").get(z["route"],"error")
                x.update(target=x[test],route=z["route"],active=z["active"])
    else:
        fits=fit_jobs(meta["labels"])
        assert {a:sha(j/"result/responses.jsonl") for a,j in fits.items()}==meta["answers"]
        assert set(by)==set(fits)|({"sft"} if "initial" in meta else set())
        if "initial" in meta:
            from .initial import original
            original_rows,sig=original()
            assert sig==meta["initial"]
            assert all((u["id"],u["reply"],u["ntokens"])==(x["id"],x["content"],len(x["tokens"]))
                       for u,x in zip(by["sft"],original_rows,strict=True))
    for arm,ls in by.items():
        for x in ls:
            x.update(capped=x["ntokens"]==192,empty=not x["reply"].strip())
            if not exp:x.update({k:x["flags"][k] for k in FLAGS})
        lines(dest/(arm+".jsonl"),ls)
    groups={"all":lambda t:True,"text":lambda t:not t["image"],"image":lambda t:t["image"]}
    if exp:
        groups["active"]=lambda t:t["active"]
        groups.update({z:(lambda t,z=z:t["route"]==z) for z in sorted({x["route"] for x in route})})
    else:
        groups.update({k:(lambda t,mask=mask:mask[t["i"]]) for k,mask in evidence_groups().items()})
    contrasts=EXP if exp else COMPARISONS
    if not exp and "sft" in by:contrasts=COMPARISONS+[(a,"sft") for a in fits]
    out={}
    for name,keep in groups.items():
        subset={a:[x for x in ls if keep(x)] for a,ls in by.items()}
        out[name]=metrics(subset,LOCAL+(("target",) if exp else FLAGS),contrasts)
    assert out["all"]["n"]==(128 if exp else 140) and out["text"]["n"]==(82 if exp else 86)
    assert out["all"]["q"]==(57 if exp else 92)
    meta=dict(source=folder.name,lock=sha(folder/"lock.json"),mode=meta["mode"],answers=meta["answers"],initial=meta.get("initial"),
              records={a:sha(dest/(a+".jsonl")) for a in by},counts=out,api=0)
    dump(dest/"verified.json",meta)
    for x in ("all","text"):
        print(x,out[x]["arms"],flush=True)

def allow(tag,why):
    assert why.strip() and len(why)>10
    loc=R/tag/"verified.json"
    m=read(loc)
    assert m["mode"]=="dev" and m["counts"]["all"]["n"]==140
    assert all(sha(loc.parent/(a+".jsonl"))==v for a,v in m["records"].items())
    dump(R/"local_value.json",dict(answers=m["answers"],proceed=True,why=why,review=loc.relative_to(R).as_posix(),
                 review_sha=sha(loc),ledger=check()))

def per_training(job,dest):
    verified=read(job/"verified.json")
    assert verified["detail"]==sha(job/"detail.jsonl")
    details=rows(job/"detail.jsonl")
    events=rows(job/"result/rollouts.jsonl")
    steps=rows(job/"result/steps.jsonl")
    history=[]
    for t,z in zip(details,events,strict=True):
        i=t["i"];k=t["cut"];n=len(z["gold"])-k
        assert t["id"]==z["id"] and k==z["k"] and t["accepted"]==z["accepted"]
        trial=dict(**t,old_text=engine().decode(z["tokens"]),ce_length=n)
        if t["accepted"]:
            assert n>=1
            v=z["teacher_feedback"];p=z["student"]
            margin=v[0]-v[1]; diff=margin-(z["teacher_plain"][0]-z["teacher_plain"][1])
            assert abs(diff-t["teacher_gain"])<1e-7
            soft=(math.exp(v[0])-math.exp(v[1]))-(math.exp(p[0])-math.exp(p[1]))
            # The remote observer uses CPU float32 softmax on 152,064 entries, whereas the
            # training loss normalizes log probabilities on GPU. Keep both observations.
            # Never infer direction from a flip within their numerical disagreement.
            gap=abs(soft-t["direction"])
            assert gap<1e-4, (i,soft,t["direction"],gap)
            r=read(job/"live"/f'{t["step"]:02d}'/"reviews.json")[i%4]["outcome"]["edit"]
            assert t["quote"]==r["quote"]["quote"]
            single=lambda token:engine().decode([token],skip_special_tokens=False)
            trial.update(delta_old=diff,margin=margin,ce_prior=(1-math.exp(p[0])+math.exp(p[1]))/n,
                kl_local=soft,observer_gap=gap,stable_local=soft if abs(soft)>max(gap,EPS) else 0.,
                feedback_new=math.exp(v[0]),feedback_old=math.exp(v[1]),
                student_new=math.exp(p[0]),student_old=math.exp(p[1]),
                old_piece=single(t["old"]),new_piece=single(t["new"]),teacher_base=z["teacher_plain"],
                quote_tokens=r["quote"]["tokens"],changed_in_quote=r["quote"]["tokens"][0]<=k<r["quote"]["tokens"][1],
                same_prefix_max=z.get("same_prefix_bf16_max_diff"))
            if t["ce"] and t["kl"]:
                trial["direct_ratio"]=z["kl"]["at_cut"]/z["ce"]["at_cut"]
        history.append(trial)
    lines(dest/(verified["key"]+"_fit.jsonl"),history)
    fixed=[x for x in history if x["accepted"]]
    def digest(ls):
        return dict(n=len(ls),k_in_quote=sum(int(z["changed_in_quote"]) for z in ls),
              teacher_shift=summary([x["delta_old"] for x in ls],EPS),
              teacher_margin=summary([x["margin"] for x in ls],EPS),
              student_margin=summary([x["student"] for x in ls],EPS),
              dot_ce_kl=summary([x["dot"] for x in ls],1e-8),
              kl_local=summary([x["stable_local"] for x in ls]),observer_gap=max((z["observer_gap"] for z in ls),default=0))
    s=digest(fixed)
    s["by_kind"]={g:digest([x for x in fixed if x["kind"]==g]) for g in sorted({z["kind"] for z in fixed})}
    keys=("accepted","n","fit","steps","categories","kinds","ce","kl","edited_ce","edited_kl","min_change","min_gradient",
          "first_exact_replication","mean_cosine","negative","unmodified_teacher","student","empty","capped","seconds")
    s["trace"]={k:verified[k] for k in keys}
    s["review"]=dict(Counter(x["decision"] for x in history))
    s["gradient"]={k:summary([x[k] for x in steps]) for k in ("ce_norm","kl_norm","grad","student_change","tensors_changed")}
    s["max_relative"]=max(z[k]["relative"] for z in events for k in ("ce","kl") if z[k])
    s["max_abs"]=max(z[k]["absolute"] for z in events for k in ("ce","kl") if z[k])
    s["max_prompt_delta"]=max((z["same_prefix_max"] or 0 for z in fixed),default=None)
    ratio=[z["direct_ratio"] for z in fixed if "direct_ratio" in z]
    s["kl_vs_ce_at_cut"]=dict(n=len(ratio),kl_higher=sum(a>1 for a in ratio),median=statistics.median(ratio) if ratio else None)
    s["median_edited_length"]=statistics.median(x["ce_length"] for x in fixed) if fixed else None
    return s,history

def training(labels,dest,smoke=False):
    if smoke:
        jobs={t.split("_")[0]:R/t for t in labels}
        assert set(jobs)==set(ARMS) and all(read(d/"verified.json")["smoke"] for d in jobs.values())
    else:jobs=fit_jobs(labels)
    stats={};data={}
    for arm,folder in jobs.items():
        stats[arm],data[arm]=per_training(folder,dest)
    first=[read(d/"verified.json")["start"] for d in jobs.values()]
    assert len(set(first))==1
    matching={}
    for a,b in COMPARISONS:
        assert [z["id"] for z in data[a]]==[z["id"] for z in data[b]]
        matches=[z["i"] for z,w in zip(data[a],data[b],strict=True) if z["binding"]==w["binding"]]
        assert matches[:4]==[0,1,2,3]
        matching[a+"-"+b]=dict(identical=matches,overlap=[x["i"] for x,y in zip(data[a],data[b],strict=True) if x["accepted"] and y["accepted"]])
    first_grad=[]
    for a,b,c in zip(data["ce"][:4],data["kl"][:4],data["mix"][:4],strict=True):
        assert a["accepted"]==b["accepted"]==c["accepted"]
        if not a["accepted"]:continue
        assert a["target"]==b["target"]==c["target"] and b["kl_local"]==c["kl_local"]
        first_grad.append(dict(i=a["i"],name=a["q"],old=a["old_piece"],new=a["new_piece"],quote=a["quote"],
             k=a["cut"],ce_tokens=a["ce_length"],ce_direct=a["ce_prior"]/4,kl_direct=b["kl_local"]/4,
             mix_direct=(a["ce_prior"]+b["kl_local"])/8))
    result=dict(technical=smoke,training=stats,bindings=matching,first_grad=first_grad,initial=first[0],
                input={k:sha(f/"verified.json") for k,f in jobs.items()},labels=labels,api=0)
    dump(dest/"verified.json",result)
    print("technical",smoke,"review",[(k,v["n"]) for k,v in stats.items()],"first",first_grad,flush=True)

def grades(path):
    cfg=read(path/"verified.json")
    assert cfg["config"]==CFG
    results={}
    for key,v in cfg["results"].items():
        f=path/(key+".jsonl")
        assert sha(f)==v["sha"] and v["n"]==140
        ls=rows(f)
        for z in ls:
            assert (z["scores"] is None)==(z["record"] is None)
            if z["record"] is not None:assert sha(Path(z["record"]["source"]))==z["record"]["sha"]
        assert sum(z["scores"] is not None for z in ls)==v["valid"]
        results[key]=ls
    return results

def main_scores(dest,tag):
    stage=R/tag
    current=grades(stage)
    assert set(current)==set(ARMS)
    prev={a:x for d in sorted(PREV.glob("eval[0-9][0-9]")) for a,x in grades(d).items()}
    assert set(prev)=={"demo","jointdk","oec","first","full"}
    dev=rows(P/"dev.jsonl")
    ids=[qid(x) for x in dev]
    assert len(set(ids))==92
    for k,ls in {**current,**prev}.items():
        assert [t["id"] for t in ls]==[x["id"] for x in dev]
        for i,z in enumerate(ls):
            assert z["index"]==i and (z["scores"] is None or z["record"]["scores"]==z["scores"])
    arrays={k:matrix(v) for k,v in {**current,**prev}.items()}
    sel={"all":np.ones(140,dtype=bool),"text":np.array(["image_" not in header(x) for x in dev])}
    sel["image"]=~sel["text"]
    sel.update({k:np.array(mask,dtype=bool) for k,mask in evidence_groups().items()})
    assert sel["image"].sum()==54
    contrasts=COMPARISONS+[(a,"demo") for a in ARMS]+[("ce","first"),("mix","jointdk")]
    out={}
    for group,mask in sel.items():
        qs=[z for z,m in zip(ids,mask,strict=True) if m]
        out[group]=dict(n=len(qs),questions=len(set(qs)),arms={k:describe(mat[mask]) for k,mat in arrays.items()},
            differences={a+"-"+b:contrast(arrays[a][mask],arrays[b][mask],qs) for a,b in contrasts})
    cl=check()
    accounts={k:ledger(R/k) for k in ("review","content/calls")}
    assert cl["total"]==accounts["review"]["claims"] and cl["calls_content"]==accounts["content/calls"]["claims"]
    result=dict(arms=list(current),grade=tag,sha=sha(stage/"verified.json"),protocol=CFG,metrics=out,source=cl,
                calls=cl["total"]+cl["calls_content"],services=accounts)
    dump(dest/"verified.json",result)
    print("scores",{k:v["mean"]["mean4"] for k,v in out["all"]["arms"].items()})
    print("contrasts",{k:x["mean4"] for k,x in out["all"]["differences"].items()})
    print(accounts)

if __name__=="__main__":
    hidden()
    mode,name,*args=sys.argv[1:]
    if mode=="allow":allow(name," ".join(args))
    else:
        assert name.isalnum()
        dest=R/name
        dest.mkdir()
        if mode=="local":local(R/args[0],dest)
        elif mode in ("technical","train"):training(args,dest,mode=="technical")
        elif mode=="scores":main_scores(dest,args[0])
        else:raise ValueError(mode)
