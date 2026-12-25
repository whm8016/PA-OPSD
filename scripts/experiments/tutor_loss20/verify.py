"""Check per-step supervision and fingerprints against the original run, with no API."""
import math,sys
from . import R,DK,BASE,WITH_SCALE as MODES,SRC,sha,read,dump,rows
from ..dk_teacher128.checks import check_train

def authorize(arm):
    for k in sorted({"b0",arm}):
        ok=sorted(R.glob(k+"_smoke*/verified.json"))
        assert ok and read(ok[-1])["passed"]
        cfg=read(ok[-1].parent/"payload/bind.json")
        script="learn.py" if k in MODES else "targeted.py"
        assert cfg["sha"]["learn.py"]==sha(SRC/script) and cfg["plan"]==sha(R/"plan.json")
        if k not in MODES:
            assert cfg["sha"]["signals.py"]==sha(SRC/"signals.py")
        assert read(ok[-1])["steps"]==1 and read(ok[-1])["n"]==4
        assert read(ok[-1])["sha"]==sha(ok[-1].parent/"result/responses.jsonl")
        assert read(ok[-1])["deterministic"]
    same=[read(f) for f in R.glob("b0_smoke*/verified.json") if read(f).get("deterministic")]
    assert len(same)>=2 and len({r["student"] for r in same})==len({r["sha"] for r in same})==1

def verify(job):
    p=job/"payload"
    cfg=read(p/"bind.json")
    k=cfg["key"]
    smoke=cfg["smoke"]
    expected=DK/("smoke_joint01" if smoke else "joint01")
    assert read(job/"returned.json")["exit"]==0
    assert all(sha(job/name)==h for name,h in read(job/"returned.json")["files"].items())
    assert all(sha(p/name)==h for name,h in cfg["sha"].items())
    assert cfg["plan"]==sha(R/"plan.json")
    if k not in MODES:
        from .extras import extra_check
        extra_check(job,cfg)
    else:
        assert MODES[k]==cfg["method"]
    if k=="b4": assert cfg["supplement"]==sha(R/"预案.md")
    check_train(job,"joint",smoke)
    z=job/"result"
    stats=rows(z/"supervision.jsonl")
    steps=rows(z/"steps.jsonl")
    roll=rows(z/"rollouts.jsonl")
    out=rows(z/"responses.jsonl")
    src=rows(expected/"result/rollouts.jsonl")
    done=read(z/"done.json")
    assert done["teacher"]==BASE and done["seed"]==42 and done["smoke"]==smoke
    assert len(stats)==len(steps)==(1 if smoke else 32)
    assert len(out)==(4 if smoke else 140)
    assert all(0<len(x["tokens"])<=192 for x in roll) and all(len(x["tokens"])<=192 for x in out)
    for i,(a,b) in enumerate(zip(roll,src,strict=True)):
        assert all(a[n]==b[n] for n in ("id","prompt","teacher","gold","keep","weight"))
        assert math.isclose(a["weight"],.5,rel_tol=0,abs_tol=3e-8)
        assert math.isclose(a["loss"],a["ce"]+a["weight"]*a["kl"],rel_tol=0,abs_tol=1e-10)
        if i<4:
            assert a["tokens"]==b["tokens"],("first trajectory",i)
            assert math.isclose(a["ce"],b["ce"],rel_tol=1e-5)
            assert all(math.isclose(x,y,rel_tol=1e-4,abs_tol=1e-9) for x,y in zip(a["ce_gradient"],b["ce_gradient"],strict=True))
        if k=="b0" and i<4:
            assert a==b,("b0 trajectory",i)
    for i,(s,t) in enumerate(zip(stats,steps,strict=True)):
        assert s["number"]==s["step"]==t["batch"]==i+1 and s["seed"]==42+4*i
        assert s["method"]==cfg["method"] and s["teacher_gradients"]==0 and s["student_tensors"]==392
        assert s["lr"]==5e-5 and s["batch"]==4 and s["student_change"]>0
        assert math.isclose(s["joint_norm"],t["grad"],rel_tol=1e-4),(s,t["grad"])
        assert s["ce_norm"]>0 and s["kd_norm"]>0 and abs(s["cosine"])<=1.00001
    assert len(stats[0]["checks"])==4 and max(stats[0]["checks"])<.012
    audit=read(job/"audit.json")
    det=all(s.get("deterministic",False) for s in stats)
    if k=="b0" and smoke and det:
        for other in R.glob("b0_smoke*/verified.json"):
            if read(other).get("deterministic"):
                assert audit["student"]==read(other)["student"]
                assert stats==rows(other.parent/"result/supervision.jsonl")
                assert out==rows(other.parent/"result/responses.jsonl")
    if not smoke:
        pilot=sorted(R.glob(k+"_smoke*/verified.json"))[-1].parent
        assert stats[0]==rows(pilot/"result/supervision.jsonl")[0]
        assert roll[:4]==rows(pilot/"result/rollouts.jsonl")
    pp=dict(key=k,method=cfg["method"],n=len(out),steps=len(stats),passed=True,sha=sha(z/"responses.jsonl"),deterministic=det,
            api=0,teacher=BASE,student=audit["student"],effective_l2=math.sqrt(sum(x["frobenius"]**2 for x in done["norms"].values())),
            first_error=max(stats[0]["checks"]),mean_ce=sum(x["ce_norm"] for x in stats)/len(stats),
            mean_kd=sum(x["kd_norm"] for x in stats)/len(stats),mean_cosine=sum(x["cosine"] for x in stats)/len(stats),
            empty=sum(not x["content"].strip() for x in out),cap=audit["cap"])
    if not (job/"verified.json").exists():dump(job/"verified.json",pp)
    assert pp==read(job/"verified.json")
    print("verified",job,pp)
    return pp
if __name__=="__main__":
    for tag in sys.argv[1:]:verify(R/tag)
