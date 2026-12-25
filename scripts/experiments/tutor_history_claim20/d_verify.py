"""Offline recheck of aligned old claims, timestamps, denominators and cluster CIs."""
import re
import sys
from collections import Counter
import numpy as np
from .__main__ import ROOT, read, ref, rows, sha, stamp
from .hold_lock import SQUARE


def verify(p):
    meta=read(p/"verified.json")
    assert all(sha(p/k)==v for k,v in meta["files"].items())
    by={}
    report=read(p/"summary.json")
    for z in rows(p/"evidence.jsonl"):
        key=z["panel"],z["pid"]
        a=z["arm"]
        assert a not in by.setdefault(key,{})
        prior=z["prior"]
        assert all(stamp(t)<stamp(z["question"]) for t in prior)
        assert all(t in prior for t in z["visible"])
        assert all(e["quote"] in z["text"] or z["empty"] for e in z["evidence"])
        assert ref(z["question"])==z["qid"]
        assert bool("D" in z["flags"])==bool(set("RWQ")&set(z["flags"]))
        if "R" in z["flags"]:
            assert any(group and all(t.endswith("错误") for t in group)
                       for group in [[t for t in prior if ref(t)==k] for k in z["refs"]])
        if "W" in z["flags"]:
            assert any(group and all(t.endswith("正确") for t in group)
                       for group in [[t for t in prior if ref(t)==k] for k in z["refs"]])
        by[key][a]=z
    assert len(by)==140 and all(set(t)==set(meta["source"]) for t in by.values())
    assert all(len({t["qid"] for t in v.values()})==1 for v in by.values())
    for n,row in report.items():
        batch=[v for (s,i),v in by.items() if n=="140" or n==s]
        assert len(batch)==row["n"]==int(n)
        for pair,m in row["pairs"].items():
            b,a=pair.split("-")
            for k in ["D","R","W","Q","J","P","G","A","C","K","AGC"]:
                pairs=Counter(tuple(bool(set(k)&set(v[t]["flags"])) for t in (a,b)) for v in batch)
                assert [pairs[ij] for ij in [(0,0),(0,1),(1,0),(1,1)]]==[m[k][j] for j in ["neither","new","gone","both"]]
            q=sorted({v[b]["qid"] for v in batch})
            assert q==row["questions"]
            k=np.random.default_rng(42).integers(len(q),size=(20000,len(q)))
            w=np.empty((len(q),len(batch)),dtype=int)
            for i,prob in enumerate(q):
                w[i,:]=[int(v[b]["qid"]==prob) for v in batch]
            draws=np.stack([np.bincount(v,minlength=len(q)) for v in k])
            delta=np.array([int("D" in v[b]["flags"])-int("D" in v[a]["flags"]) for v in batch])
            values=(draws@(w@delta))/(draws@w.sum(1))*100
            ci=np.percentile(values,[2.5,97.5])
            assert np.allclose(ci,[m["D"]["low"],m["D"]["high"]],atol=0.000006,rtol=0)
    print("PASS",sha(p/"verified.json"),"n",len(by))
    for a in meta["source"]:
        xx=[x[a] for x in by.values()]
        bad=[z for z in xx if "D" in z["flags"]]
        on_card=[z for z in bad if set(SQUARE.findall(z["text"]))-{z["qid"]} and not z["outside"]]
        print(a,"D",len(bad),"in-card",len(on_card),"all-correct-visible-among-D",
              sum(bool(z["visible"]) and all(t.endswith("正确") for t in z["visible"]) for z in on_card),
              "old-problems",len({k for z in bad for k in z["numbers"]}),
              "current-problems",len({z["qid"] for z in bad}),
              "literal-做对",sum("R" in z["flags"] and any("做对" in e["quote"] for e in z["evidence"]) for z in bad))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2 and re.fullmatch(r"dscore\w+",sys.argv[1])
    verify(ROOT/sys.argv[1])
