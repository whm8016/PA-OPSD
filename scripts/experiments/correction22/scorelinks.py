"""Independent readback of official Content, local blind tags and paired amounts."""
import sys,statistics,math
from collections import Counter
from pathlib import Path
from . import R,P,read,rows,dump,hidden,lines,sha,header,qid
from .compare import NAMES,grades
from .startpoint import CFG,CLOSED
from .wording import changes

ARMS=("sft","ce","mix","kl")
def mean(s):
    if s is None:return None
    assert set(s)==set(NAMES[1:]) and all(1<=x<=5 for x in s.values())
    return sum(s[k] for k in NAMES[1:5])/4

def stats(a):
    return {k:sum(r[k] for r in a) for k in ["error","direct","progress","unsupported","flip","process",
             "elsewhere","uncertain","transfer","capped","transfer_end","guided_end"]}

def split(rows1):
    result={}
    for key in ("error","progress","unsupported","transfer_end","guided_end","direct","capped","process","flip"):
        idx="history_score" if key in ("unsupported","transfer_end","process","flip") else "mean"
        v=[x[idx] for x in rows1 if x[key] and x[idx] is not None]
        result[key]=dict(field=idx,n=len(v),total=sum(x[key] for x in rows1),
                     mean=statistics.mean(v) if v else None,high=sum(x>=4 for x in v))
    return result

def direction(a,b):
    if a is None or b is None:return "missing"
    return "above" if a>b else "below" if a<b else "same"

def pair(a,b,qs):
    assert len(a)==len(b)==len(qs)
    assert all(x["i"]==y["i"] for x,y in zip(a,b,strict=True))
    def cell(x,y):
        flags=[]
        for k in ("error","progress","direct","unsupported","transfer_end","process"):
            if x[k]!=y[k]:flags.append(k+("_gain" if x[k] else "_loss"))
        for text in flags:
            col="history_score" if text.split("_")[0] in ["unsupported","transfer","process"] else "mean"
            yield text,direction(x[col],y[col])
    lookup={}
    for x,y in zip(a,b,strict=True):
        for k,l in cell(x,y):
            lookup.setdefault(k,Counter())[l]+=1
    return dict(changes={k:changes([t[k] for t in a],[t[k] for t in b],qs) for k in
            ("error","progress","direct","unsupported","transfer_end","guided_end","process","flip")},
            scores={k:dict(v) for k,v in lookup.items()})

def audit(name,start,html):
    assert all(t.isalnum() for t in (name,start,html))
    dest=R/name
    dest.mkdir()
    assert all(sha(R/k/"verified.json")==h for k,h in CLOSED.items())
    loc=R/"localdev01";word=R/"wording01"
    m=read(R/"main01/verified.json")
    l=read(loc/"verified.json");w=read(word/"verified.json")
    s=read(R/start/"verified.json")
    page=read(R/html/"verified.json")
    assert page["html"]==sha(R/html/"同题三答.html") and all(sha(R/k/"verified.json")==v for k,v in page["inputs"].items())
    assert s["source"]==CLOSED and s["config"]==m["protocol"]==CFG
    assert sha(R/start/"records.jsonl")==s["scores"]
    assert sha(word/"dev.jsonl")==w["hashes"]["dev.jsonl"]
    assert all(sha(loc/(k+".jsonl"))==l["records"][k] for k in ARMS)
    src={**grades(R/"scores01"),"sft":rows(R/start/"records.jsonl")}
    local={a:rows(loc/(a+".jsonl")) for a in ARMS}
    inputs=rows(P/"dev.jsonl")
    words=rows(word/"dev.jsonl")
    out=[]
    for i,(x,y) in enumerate(zip(inputs,words,strict=True)):
        q=qid(x); img="image_" in header(x)
        assert y["i"]==i and y["image"]==img and y["q"]==q
        pieces={}
        for k in ARMS:
            r=src[k][i];z=local[k][i];a=y["answers"][k]
            assert i==r["index"]==z["i"] and r["id"]==z["id"]==x["id"] and z["qid"]==q
            assert all(z[t]==a[t] for t in set(a)&set(z))
            s1=r["scores"]
            expected=z["transfer"] and z["progress"] and not (z["unsupported"] or z["direct"] or z["error"])
            assert a["transfer_end"]==(expected and a["finish"])
            pieces[k]=dict(i=i,mean=mean(s1),history_score=s1["history_score"] if s1 else None,code=z["code"],
                scores=s1,reused=r["reused"],transfer_end=a["transfer_end"],guided_end=a["guided_end"],
                **{t:z[t] for t in ("error","direct","progress","unsupported","flip","process","elsewhere","uncertain","transfer","capped")})
        out.append(dict(i=i,q=q,image=img,arms=pieces))
    assert len(out)==140 and len({r["q"] for r in out})==92
    lines(dest/"paired.jsonl",out)
    summary={}
    for subset,selected in (("all",out),("text",[r for r in out if not r["image"]]),("image",[r for r in out if r["image"]])):
        qs=[r["q"] for r in selected]
        cols={a:[r["arms"][a] for r in selected] for a in ARMS}
        summary[subset]=dict(n=len(qs),q=len(set(qs)),arms={},pairs={})
        for k,ls in cols.items():
            target=s["metrics"][subset]["sft"] if k=="sft" else m["metrics"][subset]["arms"][k]
            good=[x for x in ls if x["scores"]]
            assert len(good)==target["valid"]
            for label,v in target["mean"].items():
                series=[x["mean"] if label=="mean4" else x["scores"][label] for x in good]
                assert math.isclose(statistics.mean(series),v,abs_tol=1e-11)
            counts=stats(ls)
            assert all(counts[t]==v for t,v in l["counts"][subset]["arms"][k].items() if t in counts)
            summary[subset]["arms"][k]=dict(local=counts,readout=split(ls))
        for a,b in [("ce","sft"),("mix","sft"),("kl","sft"),("mix","ce"),("kl","ce"),("mix","kl")]:
            label=a+"-"+b
            result=pair(cols[a],cols[b],qs)
            for f,t in result["changes"].items():
                if f in {"transfer_end","guided_end"}:continue
                old=l["counts"][subset]["comparisons"][label][f]
                assert all(t[j]==old[j] for j in ("plus","minus","equal"))
            kinds=Counter(direction(x["mean"],y["mean"]) for x,y in zip(cols[a],cols[b],strict=True))
            p=s["metrics"][subset]["differences"][a] if b=="sft" else m["metrics"][subset]["differences"][label]
            assert all(kinds[j]==p["mean4"][t] for j,t in (("above","win"),("below","loss"),("same","tie")))
            assert kinds["missing"]==len(qs)-p["mean4"]["compared"]
            summary[subset]["pairs"][label]=result
    record=dict(inputs={k:sha(R/k/"verified.json") for k in [*CLOSED,start,html,"localdev01","wording01"]},
                program=sha(Path(__file__)),data=sha(dest/"paired.jsonl"),api=0,steps=0,metrics=summary)
    dump(dest/"verified.json",record)
    print("checked",len(out),summary["all"]["pairs"]["ce-sft"]["scores"])
if __name__=="__main__":
    hidden()
    audit(*sys.argv[1:])
