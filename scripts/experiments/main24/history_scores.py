"""Decompose prior official scores only. This module never estimates missing judgments."""
import re
from statistics import mean
import sys

import numpy as np

from . import R, DEV, dump, lines, read, rows, sha
from . import baseline,readout
from ..dk_joint42 import header, qid

METRICS=(*baseline.METRICS,"content","overall_score")
PAIRS=(("M2","M1"),("M1","M0"),("M2","M0"))


def get(person,key):
    return person["content"] if key=="content" else person["scores"][key]


def bucket(x,y):
    assert x["image"]==y["image"]
    if x["image"]:
        return "image"
    if x["local"]["M"]:
        return "both" if y["local"]["M"] else "added"
    return "removed" if y["local"]["M"] else "neither"


def compare(x,y,parts):
    assert len(x)==len(y)==len(parts)==140
    assert all(a["id"]==b["id"] and a["q"]==b["q"] for a,b in zip(x,y,strict=True))
    out={}
    for group in ("all","text","image","both","added","removed","neither"):
        indices=[i for i,c in enumerate(parts) if c==group or group=="all" or group=="text" and c!="image"]
        if not indices:
            continue
        questions=[x[i]["q"] for i in indices]
        measures={}
        for flag in METRICS:
            a,b=(np.array([get(v[i],flag) for i in indices],dtype=float) for v in (x,y))
            item=dict(n=len(a),first=float(a.mean()),second=float(b.mean()),total=float((a-b).sum()),
                      changed=float((a-b).mean()),up=int(sum(a>b)),down=int(sum(a<b)),tie=int(sum(a==b)))
            if group in ("all","text","image"):
                item["interval"]=baseline.ref.contrast(a,b,questions)
            measures[flag]=item
        out[group]=dict(n=len(indices),questions=len(set(questions)),scores=measures)
    for key in METRICS:
        assert out["all"]["scores"][key]["total"]==sum(out[s]["scores"][key]["total"] for s in ("text","image"))
        assert out["text"]["scores"][key]["total"]==sum(z["scores"][key]["total"] for s,z in out.items()
                                                    if s not in ("all","text","image"))
    assert out["text"]["n"]==86 and out["image"]["n"]==54
    return out


def run(tag,blind=None):
    assert re.fullmatch("prior[0-9]{2}",tag)
    d=R/tag
    d.mkdir()
    grades=baseline.retrieval()
    proof=read(baseline.DEST/"verified.json")
    panel=rows(DEV)
    marks=grades
    if blind:
        assert re.fullmatch("blind[0-9]{2}",blind)
        folder=R/blind
        v=read(folder/"verified.json")
        assert v["lock"]==sha(folder/"lock.json")
        mix=readout.audit(folder)
        marks={k:mix[k+"b"] for k in grades}
        assert all(read(folder/"binding.json")["sources"][k+"b"]==proof["results"][k]["actual"]
                   for k in grades)
    for key,lst in grades.items():
        for p,h,x in zip(panel,marks[key],lst,strict=True):
            assert x["id"]==h["id"]==p["id"] and x["q"]==h["q"]==qid(p)
            assert x["image"]==h["image"]==("image_" in header(p))
            assert x["content"]==mean(x["scores"][k] for k in baseline.METRICS)
    data=[]
    stats={}
    for a,b in PAIRS:
        key=a+"_"+b
        parts=[bucket(x,y) for x,y in zip(marks[a],marks[b],strict=True)]
        info=compare(grades[a],grades[b],parts)
        assert info["all"]["scores"]["content"]["interval"]==proof["pairs"][key]["content"]
        stats[key]=info
        for i,(x,y,g) in enumerate(zip(grades[a],grades[b],parts,strict=True),1):
            data.append(dict(i=i,id=x["id"],q=x["q"],pair=key,group=g,
                             first=marks[a][i-1]["code"],second=marks[b][i-1]["code"],
                             difference={k:get(x,k)-get(y,k) for k in METRICS}))
        print(key,{s:(x["n"],round(x["scores"]["content"]["total"],3)) for s,x in info.items()})
    lines(d/"differences.jsonl",data)
    dump(d/"verified.json",dict(official=sha(baseline.DEST/"verified.json"),dev=sha(DEV),
        source=sha(__file__),recheck=sha(R/blind/"verified.json") if blind else None,
        differences=sha(d/"differences.jsonl"),api=0,scores="historical only",pairs=stats))


if __name__=="__main__":
    run(*sys.argv[1:])
