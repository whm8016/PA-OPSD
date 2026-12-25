"""Offline reproducibility check. The two studies never pool denominator or labels."""
import argparse
from collections import Counter
from math import isclose
from pathlib import Path
import shutil
import traceback

from sklearn import __version__ as sklearn_version
from sklearn.metrics import accuracy_score, cohen_kappa_score

from ..tutor_agree20 import O, SAMPLE, SRC, dump, freeze, lines, log, read, rows, sha, signed, stage
from ..tutor_agree20.agreement import combine, complete
from ..tutor_agree20.review import bind_hash, open_deck, validate_code
from .__main__ import ANCHOR_SHA, DATA, JOBS, base, folder, verify

PRIMARY = "158ff5eaa0ff3d65b920f9b888d6aeeee5111903d1ecd1ab6c2813eb6c2f320a"
HISTORY = "58bca2805e3f9aa82dd3c6f6ac237c9ee992e5efe66a1314a100f447e33ae997"
MAIN_REPORT = "4721c6e41fd9078daad7e3c88576394fb0704a381df340372f95a9be102267db"
FIRST = O/"tutor_readout20_20261220_r1"
EARLY = "labels_cal01 detlabels01 b1labels01 b2labels01 b3labels01 sftlabels01 b5labels01 b4labels01 livelabels01".split()
PRIMARY_FIRST = EARLY + "b8labels01 alwayslabels01 b7labels01 masklabels01 b6labels01 placebolabels01 r0labels01 selectlabels01 r1labels01 brieflabels01".split()
HISTORICAL_FIRST = EARLY + ["dkpluslabels01"]


def checked_batch(history):
    assert sha(stage("lock06")/"locked.json")==PRIMARY
    assert sha(folder("lock01")/"history_locked.json")==HISTORY
    main, indices=complete("lock06")
    assert verify(folder("lock01"))["occurrences"] == 96
    if not history:
        text={}
        for j in range(1,7):
            _,page,ids=open_deck(stage(f"deck{j:02d}"))
            for r in ids:
                if r["j"] is not None:
                    text[r["key"]]=page[r["j"]-1]
        assert main.keys()==text.keys()
        return main,indices,text
    # Second-reader reuse is bounded by lock03 and the independent historical seal.
    pool=base()
    for r in rows(folder("lock01")/"labels.jsonl"):
        assert r["key"] not in pool
        pool[r["key"]]=r
    _,page,indices=open_deck(folder("deck01"))
    codes={r["key"]:pool[r["key"]] for r in indices}
    text={}
    answers={k:rows(DATA/(arm+"01")/"result/responses.jsonl") for k,(arm,_) in JOBS.items()}
    for r in indices:
        body=answers[r["group"]][r["ix"]]["content"]
        assert bind_hash(r["q"],body)==r["key"]
        text[r["key"]]={"answer":body}
    assert len(indices)==96 and len(codes)==96
    return codes,indices,text


def first_inputs(history):
    names=HISTORICAL_FIRST if history else PRIMARY_FIRST
    if history:
        assert len(names)==10 and names[-2:]==["livelabels01","dkpluslabels01"]
    else:
        assert len(names)==19 and "dkpluslabels01" not in names
    return [FIRST/name/"labels.jsonl" for name in names]


def sklearn_audit(pairs):
    u,v=map(list,zip(*pairs,strict=True))
    out={}
    for field,fn in [("main",lambda c:c[0]),("error",lambda c:int(c[0]=="E")),
                     ("disclosure",lambda c:c[1]),("double_code",lambda c:c)]:
        x,y=list(map(fn,u)),list(map(fn,v))
        vals={"agreement":float(accuracy_score(x,y)), "matches":int(accuracy_score(x,y,normalize=False))}
        if field in ("main","error"):
            vals["kappa"]=float(cohen_kappa_score(x,y))
        out[field]=vals
    return out


def compute(dest, history):
    second,idx,text=checked_batch(history)
    proof=[]
    first={}
    for p in first_inputs(history):
        data=rows(p)
        n=0
        for a in data:
            k=a["key"]
            if k not in second:
                continue
            b=second[k]
            assert a["q"]==b["q"]
            for c in (a,b):
                validate_code(c["main"]+c["disclosure"],c["excerpt"],c["reason"],text[k]["answer"])
            assert k not in first, "first-reader records must be unambiguous"
            first[k]=a
            n+=1
        proof.append(dict(name=p.parent.name,path=p.as_posix(),sha=sha(p),rows=len(data),selected=n))
    report,pairs=combine(first,second,idx)
    records=[dict(r,first=pairs[r["key"]][0],second=pairs[r["key"]][1]) for r in idx]
    freq=Counter(r["key"] for r in idx)
    diffs=[dict(key=k,q=first[k]["q"],n=freq[k],first=first[k],second=second[k],answer=text[k]["answer"])
           for k,codes in pairs.items() if codes[0]!=codes[1]]
    if not history:
        p=stage("compare01")
        assert sha(p/"complete.json")==MAIN_REPORT
        primary=signed(p,"complete.json")
        assert primary["second"]==PRIMARY
        assert [d["sha"] for d in primary["first"]]==[d["sha"] for d in proof]
        assert records==rows(p/"occurrences.jsonl") and report==read(p/"agreement.json")
    checks={
        "by_occurrence":sklearn_audit([pairs[r["key"]] for r in idx]),
        "by_unique":sklearn_audit(list(pairs.values()))
    }
    for level,summary in checks.items():
        for field,values in summary.items():
            for k,v in values.items():
                assert isclose(v,report[level][field][k],rel_tol=0,abs_tol=1e-12)
    dump(dest/"agreement.json",report)
    dump(dest/"independent_check.json",checks)
    dump(dest/"first_files.json",proof)
    lines(dest/"differences.jsonl",diffs)
    lines(dest/"occurrences.jsonl",records)
    shutil.copyfile(Path(__file__),dest/"compare.py")
    shutil.copyfile(SRC/"agreement.py",dest/"agreement.py")
    keys=["agreement.json","independent_check.json","first_files.json","differences.jsonl",
          "occurrences.jsonl","compare.py","agreement.py"]
    receipt=freeze(dest,"complete.json",keys,study="historical" if history else "primary",
                   primary_lock=PRIMARY,history_lock=HISTORY,history_anchor=ANCHOR_SHA if history else None,
                   sample=sha(SAMPLE/"frozen.json"),learner_steps=0,api=0,gpu=0,official_scores=0,
                   groups=len(set(r["group"] for r in idx)),unique=len(second),repeated=len(records),
                   sklearn=sklearn_version,original_primary_compare=None if history else MAIN_REPORT)
    print(dict(n=len(records),unique=len(second),diffs=len(diffs),receipt=receipt,metrics=checks))


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("which",choices=["history","primary"])
    p.add_argument("stage")
    args=p.parse_args()
    historical=args.which=="history"
    dest=folder(args.stage) if historical else stage(args.stage)
    dest.mkdir(parents=True,exist_ok=False)
    log(dest,"start",which=args.which)
    try:
        compute(dest,historical)
        log(dest,"done")
    except BaseException as err:
        log(dest,"failed",why=type(err).__name__,trace=traceback.format_tb(err.__traceback__))
        raise

if __name__=="__main__":
    main()
