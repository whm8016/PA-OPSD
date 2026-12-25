"""Separate history-card text from teacher demonstration and supervised CE mentions."""
import argparse
from collections import Counter
from pathlib import Path
import re
import shutil
import traceback

from . import ROOT,dump,lines,read,rows,sha
from .__main__ import log,stage
from .fit_review import DIRS,split_prompt


def demo_text(message):
    s=message[1]["content"]
    start="教学示范中可参考的片段（仅供备课）\n"
    end="\n请按给定学情和指定策略写给学生"
    assert s.count(start)==s.count(end)==1
    return s.split(start,1)[1].split(end,1)[0]


def mentions(s, current, selected, visible, successes):
    refs=set(re.findall(r"[\[【]\s*([0-9]+)\s*[\]】]",s))-{current}
    return dict(any=bool(refs),selected=selected in refs,other_success=bool(refs&(successes-{selected})),
                visible=bool(refs&visible),card_wrong=bool(refs&(visible-successes)),
                outside=bool(refs-visible),qids=sorted(refs))


def run(dest):
    prev=ROOT/"fit_review02"
    assert all(sha(prev/k)==v for k,v in read(prev/"complete.json")["sha"].items())
    train={a:rows(p/"payload/fit.jsonl") for a,p in DIRS.items()}
    paths={a:sha(p/"payload/fit.jsonl") for a,p in DIRS.items()}
    details=rows(prev/"training.jsonl")
    panel=rows(DIRS["select"]/"panel.jsonl")
    out=[]
    for i,(p,t) in enumerate(zip(panel,details,strict=True)):
        bodies=[demo_text(train[a][i]["teacher"]) for a in DIRS]
        ce=[train[a][i]["content"] for a in DIRS]
        assert len(set(bodies))==len(set(ce))==1
        assert all(train[a][i]["id"]==p["id"]==t["id"] for a in DIRS)
        src=split_prompt(train["joint"][i]["teacher"])[1]
        good={h.splitlines()[0].strip("[]") for h in src if h.endswith("结果: 正确")}
        visible={h.splitlines()[0].strip("[]") for h in src}
        args=(p["current"],t["near"],visible,good)
        near=t["near"]
        score=p["rank"]["ranks"][near]["score"] if near else None
        out.append(dict(ix=i,current=p["current"],selected=near,kind=t["kind"],score=score,
                        teacher=mentions(bodies[0],*args),ce=mentions(ce[0],*args)))
    assert len(out)==128
    summary={k:{b:sum(x[k][b] for x in out) for b in out[0][k] if b!="qids"} for k in ("teacher","ce")}
    summary["fallback_tag_overlap"]=dict(Counter(x["score"][1] for x in out if x["kind"]=="fallback"))
    summary.update(people=128,api=0,gpu=0)
    dump(dest/"summary.json",summary)
    lines(dest/"by_person.jsonl",out)
    dump(dest/"complete.json",dict(first=paths,original=sha(prev/"complete.json"),
        panel=sha(DIRS["select"]/"panel.jsonl"),
        outputs={k:sha(dest/k) for k in ("fit_cues.py","summary.json","by_person.jsonl")}))
    print(summary)


if __name__=="__main__":
    if not __debug__: raise RuntimeError("Enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("stage")
    dest=stage(p.parse_args().stage)
    dest.mkdir(exist_ok=False)
    shutil.copyfile(Path(__file__),dest/"fit_cues.py")
    log(dest,"start")
    try:
        run(dest)
        log(dest,"done")
    except BaseException as err:
        log(dest,"failed",reason=type(err).__name__,trace=traceback.format_tb(err.__traceback__))
        raise
