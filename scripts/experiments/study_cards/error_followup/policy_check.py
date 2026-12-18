"""Audit the arm-assignment inputs without reading generated content."""
import sys,hashlib,json,traceback,shutil
from collections import Counter
from itertools import groupby
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from direct import BASE,SRC,ROOT,read,sha,save,dump
from teach_check import ids,load
from choices import PLAN,ORIG

def verify(out):
    src=BASE/"choices02"
    cfg=load(src/"config.json")
    assert sha(PLAN)==cfg["plan"]
    assert all(sha(ROOT/p)==v for p,v in cfg["sources"].items())
    assert all(sha(src/p)==v for p,v in cfg["files"].items())
    def raw(k):return sum((read(SRC/a/(k+".jsonl")) for a in ("inventory01","replica01")),[])
    p=raw("samples");ev=raw("events");y=raw("labels")
    it={a["q"]:a for a in read(BASE/"routes01/items.jsonl")}
    def related(q,h):
        for k in it[h]["paths"]:
            if k in it[q]["paths"]:return 1.
        for k in it[h]["paths"]:
            if k.count(" > ")<3:continue
            if any(k.rpartition(" > ")[0]==v.rpartition(" > ")[0] for v in it[q]["paths"]):return .5
        return 0.
    def rebuild(v,q,t):
        h=ev[(v-1)*199:v*199]
        seen=set();allrates=[];batches=[]
        for tm,rs in groupby(h,lambda r:r["t"]):
            if tm>=t:break
            group=[];matches=[]
            for x in rs:
                assert x["u"]==v and x["first"]==(x["q"] not in seen)
                seen.add(x["q"])
                if not x["first"] or it[x["q"]]["cluster"]==it[q]["cluster"]:continue
                j=x["i"];assert y[j]["i"]==j
                group.append(y[j]["y"])
                w=related(q,x["q"])
                if w:matches.append((j,w))
            if group:allrates.append(sum(group)/len(group))
            if matches:
                ix,w=zip(*matches)
                batches.append(dict(t=tm,ids=list(ix),w=max(w),rate=float(np.average([y[j]["y"] for j in ix],weights=w))))
        tail=batches[-5:]
        return dict(total=sum(allrates)/len(allrates) if allrates else .75,n=len(allrates),batches=tail,
          weight=sum(b["w"] for b in tail),success=sum(b["w"]*b["rate"] for b in tail))
    tok=Tokenizer.from_file(".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json")
    no_ties=read(ROOT/"grounded_replication_20261216_r1/paired.jsonl")
    ori=read(ORIG/"uniform/generate/responses.jsonl")
    report={};records=[]
    for stage in ("pilot","dev"):
        orig=read(src/(stage+".jsonl"))
        own=read(src/(stage+"_policy.jsonl"))
        ask,hint=(read(src/(stage+"_"+k+".jsonl")) for k in ("ask","hint"))
        for i,(r,o,a,b) in enumerate(zip(own,orig,ask,hint,strict=True)):
            u,q,t=r["u"],r["q"],r["t"]
            assert a["id"]==b["id"]==o["id"]==r["id"]==p[u-1]["id"]
            assert q==p[u-1]["current"] and t==p[u-1]["time"]
            assert a["public"][0]==b["public"][0]==o["public"][0]
            for e in (a,b):
                assert e["public"][1]["content"].split("本次只推进一步。")[0]+"请直接写教学反馈。"==o["public"][1]["content"]
            assert len(ids(a["public"],tok))==len(ids(b["public"],tok))<32768-192
            z=rebuild(u,q,t)
            assert z==r["current"]
            donor=r["donor"]
            if donor:
                assert donor<=420 and donor!=u
                d=rebuild(donor,q,t)
                assert d==r["donor_state"]
            else:d=z
            for m,h in (("own",z),("other",d),("total",dict(weight=0,success=0))):
                pred=(2*z["total"]+h["success"])/(h["weight"]+2)
                assert abs(pred-r["score"][m])<1e-10 and r["choice"][m]==("ask" if pred>=.75 else "hint")
            tie=any(x["t"]==t for x in ev[(u-1)*199:u*199])
            if stage=="dev":
                assert ori[i]["id"]==no_ties[i]["id"]==o["id"] and ids(o["public"],tok)==ori[i]["prompt"]
                assert no_ties[i]["no_ties"]== (not tie)
            records.append(dict(stage=stage,u=u,q=q,tie=tie,n_tokens=len(ids(a["public"],tok)),choice=r["choice"],
                match=bool(donor and d["weight"]==z["weight"]),evidence=z["weight"]))
        for label in ("all","strict"):
            sub=[r for r in records if r["stage"]==stage and (label=="all" or not r["tie"])]
            report[stage+"_"+label]=dict(n=len(sub),questions=len({a["q"] for a in sub}),
               max_length=max(a["n_tokens"] for a in sub),matched_weight=sum(a["match"] for a in sub),
               with_support=sum(bool(a["evidence"]) for a in sub),
               disagrees=sum(len(set(a["choice"].values()))>1 for a in sub),
               contrasts={m:sum(a["choice"]["own"]!=a["choice"][m] for a in sub) for m in ("total","other")})
    dump(out/"samples.jsonl",records)
    save(out/"verified.json",report)
    print(report)

if __name__=="__main__":
    assert __debug__ and sys.argv[1].isidentifier()
    out=BASE/sys.argv[1];out.mkdir()
    shutil.copyfile(__file__,out/"policy_check.py")
    save(out/"status.json",dict(status="running"))
    save(out/"config.json",dict(src="choices02",api=0,updates=0))
    try:verify(out)
    except Exception:
        (out/"run.log").write_text(traceback.format_exc(),encoding="utf8")
        save(out/"status.json",dict(status="failed"))
        raise
    (out/"run.log").write_text("Offline policy audit complete.",encoding="utf8")
    save(out/"status.json",dict(status="done"))
