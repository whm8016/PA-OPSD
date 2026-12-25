"""Count how many references survive when relation judgments disagree. Do not rescore responses."""
from collections import Counter
from pathlib import Path
import re
import sys
from . import R, O, SRC, P, sha, rows, dump, hidden
from . import permitted as p
from .evidence import Evidence

SOURCE="4b90ded21f618624582daaea30e996b7e2649ac52ce6c60432cc0fb68612a963"
KEYS=("progress","error","flip","process","unsupported","stale","guided_end","transfer_end")


def choices(person,old,mode):
    def direct(z):
        key=person["q"]+"|"+z["old"]
        first=z["label"]=="2"
        second=old.get(key,z["label"])=="2"
        return {"now":first,"use_earlier":second,"both":first and second,"either":first or second}[mode]
    related=[z["old"] for z in person["entries"] if direct(z)]
    allow=set(person["allowed"]) & set(related)
    return set(related), allow


def sensitivity(people,old,mode):
    c=Counter()
    for r in people:
        all_direct,allowed=choices(r,old,mode)
        c["visible"]+=int(bool(all_direct))
        c["right"]+=int(bool(allowed))
        c["unserved"]+=int(bool(r["allowed"]) and not allowed)
        for arm in p.ARMS:
            named=bool(allowed.intersection(r[arm]["refs"]))
            if mode=="now":
                assert named==r[arm]["named_fit"]
                assert bool(allowed)==r["availability"]["fit"]
            c[arm+"_named"]+=int(named)
            c[arm+"_end"]+=int(named and r[arm]["transfer_end"])
    assert c["right"]+c["unserved"]==sum(bool(x["allowed"]) for x in people)
    return dict(c)


def check(e):
    folder=R/"permitted01"
    e.check(folder/"verified.json",SOURCE)
    s=e.get(folder.name)
    deck=R/s["folder"]
    assert s["paired"]==246 and s["api"]==s["steps"]==s["forward"]==0
    assert s["lock"]==p.LOCK
    e.check(deck/"lock.json",p.LOCK)
    idx=p.get_idx(deck)
    for f in deck.rglob("*"):
        if f.is_file():e.check(f)
    for name,h in s["program"].items():e.check(SRC/name,h)
    for name,h in s["files"].items():e.check(folder/name,h)
    for name,h in s["inputs"].items():e.check(O/name/"verified.json",h)
    for name,h in p.PINS.items():e.check(name/"verified.json",h)
    for name,h in e.get("mining03")["outputs"].items():e.check(R/"mining03"/name,h)
    e.check(P/"fit.jsonl")
    e.check(P/"dev.jsonl")
    e.check(p.pairs.PROTOCOL)
    e.check(R/"卡片选题约定.md")
    e.check(R/"sourcecheck01/inspected.jsonl",e.get("sourcecheck01")["data"])
    e.check(R/"expstep01/people.jsonl",e.get("expstep01")["people"])
    for a,h in e.get("localexp01")["records"].items():e.check(R/"localexp01"/(a+".jsonl"),h)
    e.check(Path(__file__))
    q=O/"grounded42_20261220_r1/longv01/inspected.jsonl"
    e.check(q,e.get("../grounded42_20261220_r1/longv01")["inspected"])
    prev=rows(q)
    old={x["q"]+"|"+x["old"]:x["mark"] for x in prev if x["oncard"]}
    people=rows(folder/"fit.jsonl")
    dev=rows(folder/"dev.jsonl")
    assert p.prior(idx,prev,people)==s["previous"]
    assert len(people)==128 and len(dev)==140
    assert p.summary(people)==s["groups"]["fit"]["all"] and p.summary(dev,False)==s["groups"]["dev"]["all"]
    assert len(old)==s["previous"]["common"]
    tests={k:sensitivity(people,old,k) for k in ("now","both","either","use_earlier")}
    subset={}
    for a in p.ARMS:
        hit=[x[a] for x in people if x[a]["named_fit"]]
        subset[a]={"n":len(hit),**{k:sum(z[k] for z in hit) for k in KEYS},
           "backed_step":sum(z["progress"] and not z["unsupported"] for z in hit),
           "guided":[x["i"] for x in people if x[a]["named_fit"] and x[a]["guided_end"]],
           "useful":[x["i"] for x in people if x[a]["named_fit"] and x[a]["transfer_end"]]}
    return dict(sensitivity=tests,among_named=subset,source=SOURCE)


def run(output):
    hidden()
    assert re.fullmatch(r"cardcheck\d+",output)
    folder=R/output
    folder.mkdir()
    e=Evidence()
    v=check(e)
    dump(folder/"files.json",e.files)
    dump(folder/"verified.json",dict(**v,files=sha(folder/"files.json"),steps=0,forward=0,api=0))
    print(v)


if __name__=="__main__":
    run(*sys.argv[1:])
