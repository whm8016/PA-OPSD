"""Additional education-specific arms. The four primary comparisons remain unchanged."""
import shutil
import math
import re
from . import P, R, SRC, BASE, read, sha, dump, rows
from .panel import dry
from ..dk_teacher128 import qid

EXTRA={"b5":"evidence","b6":"operator","b7":"entropy","b8":"rotated"}

def package(job,arm,smoke):
    dry()
    assert arm in EXTRA
    p=job/"payload"
    p.mkdir(parents=True)
    for k in ("code.zip","fit.jsonl","dev.jsonl","gpu.py"):
        shutil.copyfile(P/k,p/k)
    shutil.copyfile(P/"learn.py",p/"original.py")
    shutil.copyfile(SRC/"targeted.py",p/"learn.py")
    shutil.copyfile(SRC/"signals.py",p/"signals.py")
    for f in p.glob("*.py"):compile(f.read_text("utf8"),f.name,"exec")
    dump(p/"bind.json",dict(arm="joint",key=arm,method=EXTRA[arm],smoke=smoke,parent=BASE,
         sha={f.name:sha(f) for f in p.iterdir()},plan=sha(R/"plan.json"),supplement=sha(R/"补充预案.md")))
    return p

def extra_check(job,cfg):
    k=cfg["key"]
    assert cfg["method"]==EXTRA[k] and sha(R/"补充预案.md")==cfg["supplement"]
    assert cfg["sha"]["signals.py"]==sha(SRC/"signals.py")
    assert cfg["sha"]["learn.py"]==sha(SRC/"targeted.py")
    assert cfg["sha"]["original.py"]==sha(P/"learn.py")
    for f in ("fit.jsonl","dev.jsonl","gpu.py","code.zip"):assert cfg["sha"][f]==sha(P/f)
    from tokenizers import Tokenizer
    from ..first8_audit.run import TOKEN
    tok=Tokenizer.from_file(str(TOKEN))
    from .signals import get_positions
    seq=rows(job/"result/decision.jsonl")
    logs=rows(job/"result/rollouts.jsonl")
    fit=rows(P/"fit.jsonl")[:len(seq)]
    total=slots=0
    for m,r,x in zip(seq,logs,fit,strict=True):
        assert m["id"]==x["id"]==r["id"] and r["tokens"]==m["tokens"] and m["qid"]==qid(x)
        assert m["rel"]<.012
        ids=m["tokens"]
        a=get_positions(lambda ids:tok.decode(ids,skip_special_tokens=False),ids,qid(x))
        assert m["marks"]==a
        if k=="b7":
            assert len(m["entropy"])==len(m["coverage"])==len(ids)
            expected=[i for i,h in enumerate(m["entropy"]) if h>.8]
            assert math.isclose(m["reverse"]+m["add_fkl"],r["kl"],rel_tol=1e-5,abs_tol=1e-6)
            assert all(0<v<=1.00001 for v in m["coverage"])
        else:
            ix=a["operator" if k=="b6" else "evidence"]
            expected=sorted((j+len(ids)//2)%len(ids) for j in ix) if k=="b8" else ix
            assert m["weight_sum"]==len(ids)+2*len(expected)
        assert m["marked"]==expected
        total+=bool(expected)
        slots+=len(expected)
    assert total>0
    aux=dict(key=k,covered=total,n=len(seq),selected=slots,all=sum(len(m["tokens"]) for m in seq),
             max_relative_error=max(m["rel"] for m in seq),api=0)
    if not (job/"exposure.json").exists():dump(job/"exposure.json",aux)
    assert read(job/"exposure.json")==aux

def run(tag):
    from .batch import run_job
    from .verify import verify,authorize
    f=re.fullmatch(r"(b[5-8])_(smoke|fit)(\d+)",tag)
    k,mode,_=f.groups()
    smoke=mode=="smoke"
    if not smoke:authorize(k)
    job=R/tag
    if not job.exists():package(job,k,smoke)
    p=job/"payload"; b=read(p/"bind.json")
    assert b["key"]==k and b["method"]==EXTRA[k] and b["smoke"]==smoke
    assert all(sha(p/n)==h for n,h in b["sha"].items())
    run_job(R,tag)
    verify(job)
