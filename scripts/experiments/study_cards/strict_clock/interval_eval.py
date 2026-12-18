"""Verify locked sensitivity predictions and compute student-level changes."""
from .train import data,start,dump,lines
from ..harness.audit import macro
from pathlib import Path
import sys
from collections import Counter


def run(out):
    assert __debug__
    prior=out.parent/"eval02"
    d=Path(sys.argv[2])
    assert (d/"status").read_text()=="complete" and (prior/"status").read_text()=="complete"
    for k,v in data.read_json(d/"lock.json").items():
        assert data.digest(Path(k))==v
    rows=data.read_jsonl(d/"blind.jsonl")
    for r,t in zip(rows,data.read_jsonl(prior/"paired.jsonl"),strict=True):
        assert all(r[k]==t[k] for k in ("id","qid","cut")) and r["refit"]==t["base"]
        r.update(old=t["old"],gold=t["gold"])
    lines(out/"paired.jsonl",rows)
    result={}
    for name,panel in [("stage",rows[:140]),("dev",rows[140:])]:
        z=result[name]={}
        assert len(panel)==140
        for key in ("old","cut","adjusted","any_clock","size_only","refit","refit_adj"):
            v=[r[key] for r in panel]
            a=macro(panel,v)
            b=macro([dict(r,old=r["refit" if key.startswith("refit") else "cut"]) for r in panel],v)
            z[key]=dict(**a,vs_strict=b["ci_macro_delta"],diff_strict=b["paired"])
            print(name,key,a["correct"],round(a["macro_f1"],5),b["paired"]["win"],b["paired"]["loss"])
        z["ties"]=sum(r["any_tie"] for r in panel)
        z["shared"]=sum(r["shared"] for r in panel)
        z["moved"]=dict(Counter(r["cut"]+" to "+r["adjusted"] for r in panel if r["cut"]!=r["adjusted"]))
    dump(out/"summary.json",result)


if __name__=="__main__":
    start(run)
