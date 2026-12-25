"""Post-lock sensitivity of old-task claims to requiring explicit whole-item success."""
import re
import shutil
import sys
import numpy as np
from datetime import datetime
from pathlib import Path
from .__main__ import ROOT, dump, lines, rows, sha, read
from .d_verify import verify


def convert(x):
    f=x["flags"]
    quotes=[e["quote"] for e in x["evidence"]]
    literal="R" in f and any(re.search("做对|答对|做得对|回答正确",t) for t in quotes)
    q="Q" in f
    narrow_q=q and x["conservative"]
    return dict(arm=x["arm"], panel=x["panel"], pid=x["pid"], qid=x["qid"],
                deck=x["deck"], key=x["key"], quotes=quotes, flags=f, values={
                    "literal_R":literal, "derived_R":"R" in f and not literal,
                    "narrow_Q":narrow_q, "Q_or_literal_R":q or literal,
                    "narrow_Q_or_literal_R":narrow_q or literal,
                    "Q_or_literal_R_or_W":q or literal or "W" in f,
                    "only_wrong_other_praise":"P" in f and not literal,
                })


def run(src, out):
    verify(src)
    rec=[convert(x) for x in rows(src/"evidence.jsonl")]
    arms=read(src/"verified.json")["source"]
    results={}
    for n,m in read(src/"summary.json").items():
        subset=[x for x in rec if n=="140" or x["panel"]==n]
        by={(x["arm"],x["panel"],x["pid"]):x for x in subset}
        grid=sorted({(x["panel"],x["pid"]) for x in subset})
        assert len(grid)==int(n) and len(by)==len(grid)*len(arms)
        q=m["questions"]
        group=np.array([q.index(by["b0",p,i]["qid"]) for p,i in grid])
        picks=np.random.default_rng(42).integers(len(q),size=(20000,len(q)))
        den=np.bincount(group)[picks].sum(1)
        output={}
        for name in m["pairs"]:
            b,a=name.split("-")
            table={}
            for key in subset[0]["values"]:
                u,v=[np.array([int(by[k,p,i]["values"][key]) for p,i in grid]) for k in [a,b]]
                d=v-u
                draws=100*np.bincount(group,weights=d)[picks].sum(1)/den
                low,high=np.quantile(draws,[.025,.975])
                table[key]=dict(a=int(u.sum()),b=int(v.sum()),both=int((u*v).sum()),
                    new=int((d>0).sum()),gone=int((d<0).sum()),neither=int(((1-u)*(1-v)).sum()),
                    pp=round(100*float(d.mean()),5),low=round(float(low),5),high=round(float(high),5))
            output[name]=table
            for col in "ab":
                assert table["literal_R"][col]+table["derived_R"][col]==m["pairs"][name]["R"][col]
            print(n, name, table["Q_or_literal_R"], table["narrow_Q_or_literal_R"])
        results[n]=output
    out.mkdir(exist_ok=False)
    lines(out/"records.jsonl",rec)
    dump(out/"summary.json",results)
    for p in [Path(__file__),Path(__file__).with_name("d_verify.py")]:
        shutil.copy(p,out)
    dump(out/"verified.json",dict(time=datetime.now().astimezone().isoformat(),source=src.name,
        bind=sha(src/"verified.json"),api=0,steps=0,analysis="post-lock explicit success sensitivity",
        files={p.name:sha(p) for p in out.iterdir()}))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3
    assert re.fullmatch(r"dscore\w+",sys.argv[1]) and re.fullmatch(r"dnarrow\w+",sys.argv[2])
    run(ROOT/sys.argv[1],ROOT/sys.argv[2])
