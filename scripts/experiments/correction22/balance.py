"""Check whether the *batch* gradient conflicts with either loss, before AdamW and clipping."""
from pathlib import Path
import sys,statistics,math,re
from . import R,read,rows,dump,lines,hidden,sha

def terms(x):
    c=x["ce_norm"];k=x["kl_norm"];dot=x["cosine"]*c*k
    assert x["n"]==4 and min(c,k)>0 and abs(x["cosine"])<=1.000001
    joined=math.sqrt(max(0.,c*c+k*k+2*dot))
    assert math.isclose(joined,x["joint_check"],abs_tol=1e-7,rel_tol=2e-5)
    assert math.isclose(joined,x["grad"],abs_tol=1e-7,rel_tol=2e-5)
    # The logged group vectors each already include 1/2. Reweight to a CE fraction w.
    def projection(w):
        return dict(weight=w,against_ce=4*(w*c*c+(1-w)*dot),against_kl=4*(w*dot+(1-w)*k*k))
    checks=[projection(w) for w in (0,.25,.5,.75,1.)]
    low=-dot/(c*c-dot) if dot<0 else 0.
    high=k*k/(k*k-dot) if dot<0 else 1.
    assert 0<=low<=high<=1
    for check in checks:
        w=check["weight"]
        if min(abs(w-low),abs(w-high))>1e-6:
            assert (min(check["against_ce"],check["against_kl"])>0)==(low<w<high)
    return dict(batch=x["batch"],edits=x["accepted"],ratio=c/k,cosine=x["cosine"],
         ce=c,kl=k,joint=x["grad"],orthogonal=math.hypot(c,k),
         relative=joined/math.hypot(c,k)-1,clipped=x["grad"]>x["clip"],
         lower=low,upper=high,checks=checks,student_change=x["student_change"])

def measures(ls):
    if not ls:return dict(n=0)
    scan=[]
    for j,w in enumerate((0,.25,.5,.75,1.)):
        subs=[x["checks"][j] for x in ls]
        scan.append(dict(ce_coef=w,both=sum(min(x["against_ce"],x["against_kl"])>1e-6 for x in subs),
             ce_negative=sum(x["against_ce"]< -1e-6 for x in subs),kl_negative=sum(x["against_kl"]< -1e-6 for x in subs),
             ce_min=min(x["against_ce"] for x in subs),kl_min=min(x["against_kl"] for x in subs)))
    return dict(n=len(ls),edits=sum(x["edits"] for x in ls),negative=sum(x["cosine"]<0 for x in ls),
            cosine=statistics.mean(x["cosine"] for x in ls),kl_larger=sum(x["ratio"]<1 for x in ls),
            med_ratio=statistics.median(x["ratio"] for x in ls),clipped=sum(x["clipped"] for x in ls),
            mean_relative=statistics.mean(x["relative"] for x in ls),
            lower=max(x["lower"] for x in ls),upper=min(x["upper"] for x in ls),sensitivity=scan)

def audit(label,tag):
    assert re.fullmatch(r"mix_fit\d+",label) and tag.isalnum()
    d=R/label
    v=read(d/"verified.json")
    assert v["key"]=="mix" and v["fit"]==128 and v["steps"]==32 and v["first_exact_replication"]
    assert read(d/"payload/bind.json")["weights"]==[.5,.5]
    assert sha(d/"result/steps.jsonl")==read(d/"returned.json")["files"]["result/steps.jsonl"]
    assert v["detail"]==sha(d/"detail.jsonl")
    steps=rows(d/"result/steps.jsonl");detail=rows(d/"detail.jsonl")
    assert len(steps)==32 and len(detail)==128
    trial=[]
    for j,x in enumerate(steps):
        assert x["batch"]==j+1 and x["lr"]==5e-5 and x["clip"]==1
        if j:assert x["before"]==steps[j-1]["after"]
        ls=detail[4*j:4*j+4]
        assert x["accepted"]==sum(y["accepted"] for y in ls)
        assert all(y["ce"] and y["kl"] and y["step"]==x["batch"] for y in ls)
        trial.append(terms(x))
    stats={k:measures([x for x in trial if use is None or bool(x["edits"])==use])
           for k,use in (("all",None),("edited",True),("fallback",False))}
    assert stats["all"]["negative"]==v["negative"] and stats["all"]["edits"]==v["accepted"]
    dest=R/tag
    dest.mkdir()
    lines(dest/"steps.jsonl",trial)
    dump(dest/"verified.json",dict(stats=stats,source=label,source_sha=sha(d/"verified.json"),data=sha(dest/"steps.jsonl"),
           implementation=sha(Path(__file__)),training=0,gpu=0,api=0))
    for k,w in stats.items():print(k,{j:a for j,a in w.items() if j!="sensitivity"},w["sensitivity"][2])
if __name__=="__main__":
    hidden()
    audit(sys.argv[2],sys.argv[1])
