"""Auditable side-by-side readout for the fixed dev set and training-only experience check."""
from pathlib import Path
from collections import Counter
import sys,math,json,statistics
from . import R,P,read,rows,sha,dump,lines,hidden,qid
from .compare import grades,NAMES
from .readback import people,recover
from .grade import fit_jobs
from .panel import get_plan

DEV=("mix","ce","kl")
EXP=("public","generic","lesson")
FLAGS=("error","progress","direct","unsupported","transfer","uncertain","flip","process","elsewhere","capped","empty")

def source(tag,exp,scored=None):
    assert tag.isalnum()
    root=R/tag
    v=read(root/"verified.json")
    assert exp==(v["mode"]=="exp")
    mode="fit" if exp else "dev"
    planning=get_plan()
    people_rows=rows(P/(mode+".jsonl"))
    orig=R/v["source"]
    assert sha(orig/"lock.json")==v["lock"]
    raw=recover(orig)
    inputs=read(orig/"verified.json")
    assert inputs["answers"]==v["answers"]
    if exp:
        e=R/inputs["labels"][0]
        check=read(e/"verified.json")
        assert check["forward"]==128 and check["steps"]==0 and not scored
        from .experience import from_snapshot
        routes=rows(from_snapshot(check["source"])/"routing.jsonl")
        assert all(sha(e/"result"/(k+".jsonl"))==v["answers"][k] for k in EXP)
    else:
        assert scored is not None and scored.isalnum()
        fs=fit_jobs(inputs["labels"])
        assert all(sha(fs[a]/"result/responses.jsonl")==v["answers"][a] for a in DEV)
        grade_path=R/scored
        assert read(R/"content/schedule.json")["answers"]==v["answers"]
        scores=grades(grade_path)
        from .compare import CFG
        assert read(grade_path/"verified.json")["config"]==CFG
    keys=EXP if exp else DEV
    if not exp and "sft" in raw:
        from .initial import original
        first,sig=original()
        assert sig==inputs["initial"]==v["initial"]
        keys=DEV+("sft",)
    local={a:rows(root/(a+".jsonl")) for a in keys}
    assert all(sha(root/(a+".jsonl"))==v["records"][a] for a in keys)
    assert len(people_rows)==(128 if exp else 140) and [x["id"] for x in people_rows]==planning[mode]
    cards=R/"cards03"
    assert sha(cards/(mode+".jsonl"))==read(cards/"verified.json")["panel"][mode]["hash"]
    fields=rows(cards/(mode+".jsonl"))
    deck=[]
    for i,(member,card) in enumerate(zip(people_rows,fields,strict=True)):
        q=qid(member)
        assert (i,q)==(card["i"],card["q"])
        msg=member["public"][-1]["content"]
        strategy=msg.split("教学策略：")[-1].splitlines()[0]
        item=dict(i=i,q=q,diagnosis=member["prediction"],strategy=strategy,**people(member),card=card,replies={})
        if exp:
            r=routes[i];assert (r["i"],r["id"],r["q"])==(i,member["id"],q)
            item["rule"]={k:r[k] for k in ("control","lesson","active","route","lengths","sources")}
        for a in keys:
            rec=local[a][i]
            assert all(rec[k]==v0 for k,v0 in raw[a][i].items())
            assert (i,q,member["id"])==(rec["i"],rec["qid"],rec["id"])
            assert item["image"]==rec["image"]
            rr=dict(text=rec["reply"],code=rec["code"],tokens=rec["ntokens"],idx=rec["answer"],
                    flags=[k for k in FLAGS if rec[k]])
            if exp:
                if rec["target"]:rr["flags"].append("target")
            elif a=="sft":
                assert first[i]["id"]==rec["id"] and first[i]["content"]==rec["reply"]
                rr.update(scores=None,mean=None,initial=True)
            else:
                z=scores[a][i]
                assert (i,rec["id"])==(z["index"],z["id"])
                rr["scores"]=[z["scores"][k] for k in NAMES[1:]] if z["scores"] else None
                rr["mean"]=statistics.mean(rr["scores"][:4]) if rr["scores"] else None
                if rr["scores"]:assert all(1<=c<=5 for c in rr["scores"])
            item["replies"][a]=rr
            assert item.setdefault("why",rec["why"])==rec["why"]
            assert item.setdefault("n",rec["n"])==rec["n"]
        deck.append(item)
    for a in keys:
        counts=v["counts"]["all"]["arms"][a]
        for k in FLAGS:
            assert counts[k]==sum(k in item["replies"][a]["flags"] for item in deck)
    return deck

def detail(dev,exp):
    meta={}
    for name,ls,keys in (("dev",dev,DEV),("exp",exp,EXP)):
        if name=="dev" and "sft" in ls[0]["replies"]:keys=DEV+("sft",)
        table={}
        for a in keys:
            rr=[x["replies"][a] for x in ls]
            graded=[x for x in rr if x.get("scores")]
            out=dict(n=len(ls),valid=len(graded),counts=dict(Counter(f for z in rr for f in z["flags"])),
                     mean=statistics.mean(x["mean"] for x in graded) if graded else None)
            if graded:
                # Descriptive, not estimates of judge error. The two rubrics ask different questions.
                for label,metric in (("error","mean"),("unsupported","history"),("direct","mean"),("transfer","history")):
                    group=[v for v in graded if label in v["flags"]]
                    values=[v["mean"] if metric=="mean" else v["scores"][0] for v in group]
                    out[label]=dict(metric=metric,n=len(group),high=sum(v>=4 for v in values),
                          mean=statistics.mean(values) if values else None)
            table[a]=out
        meta[name]=table
    return meta

def render(dest,data,meta):
    src=Path(__file__).with_name("paired.html")
    raw=json.dumps(dict(deck=data,total=meta),ensure_ascii=False,separators=(",",":"),allow_nan=False)
    raw=raw.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    tpl=src.read_text("utf8")
    path=dest/"同题三答.html"
    assert tpl.count("**DATA**")==1 and not path.exists()
    path.write_text(tpl.replace("**DATA**",raw),encoding="utf8")
    return sha(path)

if __name__=="__main__":
    hidden()
    name,d,e,score=sys.argv[1:]
    assert name.isalnum()
    dest=R/name;dest.mkdir()
    dev=source(d,False,score)
    exp=source(e,True)
    meta=detail(dev,exp)
    html=render(dest,dict(dev=dev,exp=exp),meta)
    dump(dest/"verified.json",dict(inputs={t:sha(R/t/"verified.json") for t in (d,e,score)},
         manifest=sha(R/"content/schedule.json"),meta=meta,html=html,api=0))
    print(name,html,meta)
