"""Hidden local controller for a fixed-cohort history replay."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean
import os
import re
import sys
import subprocess
from . import R, SRC, PLAN, RAW, PANEL, K, METHODS, STATIC, PINS, read, dump, lines, sha, rows


def log(p,event):
    with (p/"log.txt").open("a",encoding="utf8") as f:
        print(datetime.now().astimezone().isoformat(),event,file=f)


def code():
    return {p.name:sha(p) for p in SRC.glob("*.py")}


def run(p,stage,tag):
    from ..tutor_loss20 import hidden, DEV, FIT
    from ..tutor_retrieval20 import ranking
    from ..study_cards import classifier_content as cc
    from .features import load,replay
    from .score import run as score, choose, report, trace_groups
    hidden()
    assert stage in ("fit","dev") and sha(PANEL)==PINS[PANEL]
    assert all(sha(f)==PINS[f] for f in (STATIC,RAW[stage]))
    meta=dict(code=code(),source=sha(RAW[stage]),split=stage,archive=sha(PANEL),items=sha(STATIC),
              ranking=sha(ranking.__file__),classifier=sha(cc.__file__),plan=sha(PLAN),k=K,seed=42,steps=0,gpu=0,api=0)
    chosen=None
    if stage=="dev":
        prev=R/tag
        ok=read(prev/"verified.json")
        assert ok["split"]=="fit" and all(sha(prev/f)==h for f,h in ok["files"].items())
        assert all(meta[k]==ok[k] for k in ("code","archive","items","ranking","classifier","plan"))
        chosen=read(prev/"selected.json")
        assert set(chosen)==set(METHODS) and all(k in K for k in chosen.values())
        meta.update(frozen=tag,choice=sha(prev/"verified.json"))
        log(p,"loaded frozen choices "+str(chosen))
    dump(p/"config.json",meta)
    people=[]
    trace=[]
    targets=[]
    ids=[]
    counts=Counter()
    for cur,ev in load(stage):
        seq,stat=replay(ev)
        uid=cur["id"]
        ids.append(uid)
        counts.update(stat)
        trace.append(cur)
        assert len(seq)>0
        people.append(dict(id=uid,i=cur["i"],audit=stat,metrics=score(seq)))
        targets.extend(dict(i=cur["i"],**x) for x in seq)
        if len(people)%32==0:
            log(p,str(len(people))+" people")
    assert len(people)==len(set(ids))==(128 if stage=="fit" else 140)
    assert ids==[x["id"] for x in rows(FIT if stage=="fit" else DEV)]
    if stage=="dev":
        train_ids=read(PANEL)["fit"]
        assert not set(ids)&set(train_ids)
    lines(p/"current.jsonl",trace)
    lines(p/"history.jsonl",targets)
    lines(p/"people.jsonl",people)
    if stage=="fit":
        chosen=choose(people)
        dump(p/"selected.json",chosen)
        dump(p/"grid.json",{k:[mean(x["metrics"][k]["score"][j] for x in people) for j in range(len(K))] for k in METHODS})
    summary=dict(stage=stage,n=len(people),events=len(targets),people_no_targets=len(ids)-len(people),
            counts=dict(counts),tied=sum(x["tied"] for x in trace),old_same=sum(x["excluded_same"] for x in trace),
            accuracy=mean(x["y"] for x in targets),last=sum(x["metrics"]["tag"]["last"] for x in people),
            structure=trace_groups(trace),by_rule=report(people,chosen),fixed_k5=report(people,{k:5 for k in METHODS}))
    assert summary["tied"]+summary["old_same"]+counts["raw"]==199*len(ids)
    dump(p/"summary.json",summary)
    log(p,"complete")
    dump(p/"verified.json",dict(**meta,files={f.name:sha(f) for f in p.iterdir() if f.name not in ("run.log","launch.json")}))
    print(stage,len(people),len(targets),chosen,flush=True)


def main():
    mode,tag,stage,*extra=sys.argv[1:]
    assert stage in ("fit","dev") and len(extra)==int(stage=="dev")
    assert all(re.fullmatch("[a-z0-9_]+",x) for x in [tag,*extra])
    p=R/tag
    if mode=="start":
        p.mkdir()
        with (p/"run.log").open("xb") as log:
            a=[sys.executable,"-B","-X","utf8","-u","-m",__package__,"local",tag,stage,*extra]
            v=subprocess.Popen(a,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,env={**os.environ,"PYTHONHASHSEED":"0","MKL_NUM_THREADS":"1",
                    "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"})
        dump(p/"launch.json",dict(pid=v.pid,command=a,at=datetime.now().astimezone().isoformat()))
        print(tag,v.pid)
    elif mode=="local":
        run(p,stage,extra[0] if extra else None)
    else:
        raise ValueError(mode)


if __name__=="__main__":
    main()
