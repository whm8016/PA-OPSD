"""Check sensitivity to every existing math label. Never adjudicate a disagreement by score."""
from pathlib import Path
import sys,json
from collections import Counter
from . import R,P,PREV,read,rows,lines,dump,sha,hidden
from .readback import people,recover
from ..dk_teacher128.compare import bootstrap

PAIRS=(("demo","ce"),("jointdk","mix"))

def legacy(arm,now):
    home=PREV/("math01" if arm=="demo" else "math02")
    files=[home/(arm+".jsonl"),home/"key.jsonl",home/"blind.jsonl"]
    assert all((a["id"],a["qid"],a["text"])==(b["id"],b["qid"],b["reply"])
               for a,b in zip(rows(files[0]),now,strict=True))
    expect={x["i"] for x in now if not x["image"]}
    marks=[]
    for suffix in ("","02"):
        fl=home/f"lock{suffix}.json";fm=home/f"marks{suffix}.jsonl";files.extend([fl,fm])
        v=read(fl)
        assert sha(files[2])==v["blind"] and sha(fm)==v["marks"] and v["n"]==len(expect)==86
        out={}
        for z,k,p in zip(rows(files[2]),rows(files[1]),rows(fm),strict=True):
            i=k["i"]
            assert i not in out and k["arms"]==[arm] and z["n"]==k["n"]==p["n"]
            assert now[i]["reply"]==z["reply"] and p["main"] in ("P","E","D","U")
            out[i]=p
        assert set(out)==expect
        if "counts" in v:assert dict(Counter(t["main"] for t in out.values()))==v["counts"]
        else:assert suffix=="02" and v["marks_sha256"]==sha(fm) and v["blind_sha256"]==sha(files[2])
        marks.append(out)
    return marks,{str(f):sha(f) for f in files}

def score_diffs(old,new,ids):
    assert len(old)==len(new)==len(ids)>0
    d=[int(y)-int(x) for x,y in zip(old,new,strict=True)]
    return dict(n=len(d),old=sum(old),new=sum(new),gone=d.count(-1),added=d.count(1),
                net=sum(d),same=d.count(0),ci=bootstrap(d,ids))

def contradiction(old,new):
    # No task performance estimate is formed after discarding disputed cases.
    yes=all(old) and not any(new)
    no=not any(old) and all(new)
    return dict(gone=yes,added=no,dispute=len(set(old))>1 or len(set(new))>1,
        lower=int(all(new))-int(any(old)),upper=int(any(new))-int(all(old)))

def compare(cases,pre,post):
    text=[x for x in cases if not x["image"]]
    assert len(text)==86
    ids=[x["q"] for x in text]
    earlier=[[e["error"] for e in x["arms"][pre]["marks"]] for x in text]
    later=[[e["error"] for e in x["arms"][post]["marks"]] for x in text]
    assert all(len(x)==3 for x in earlier) and all(len(x)==2 for x in later)
    diff={str(i)+"-"+str(j):score_diffs([a[i] for a in earlier],[a[j] for a in later],ids)
          for i in range(3) for j in range(2)}
    agree=[contradiction(a,b) for a,b in zip(earlier,later,strict=True)]
    stable={k:sum(r[k] for r in agree) for k in agree[0]}
    groups={}
    for k in ("gone","added","other"):
        pool=[x for x,t in zip(text,agree,strict=True) if (t[k] if k!="other" else not (t["gone"] or t["added"]))]
        changes=[x["arms"][post]["score"]-x["arms"][pre]["score"] for x in pool]
        groups[k]=dict(people=[x["i"]+1 for x in pool],n=len(pool),better=sum(t>0 for t in changes),
            worse=sum(t<0 for t in changes),tie=changes.count(0),total=sum(changes))
    assert sum(x["n"] for x in groups.values())==len(text)
    subset={}
    for part,data in (("text",text),("all",cases)):
        a=[x["arms"][pre] for x in data];b=[x["arms"][post] for x in data]
        subset[part]={}
        for improved in (True,False):
            keep=[i for i,(x,y) in enumerate(zip(a,b,strict=True)) if x["error"]==improved and y["error"]!=improved]
            changes=[b[i]["score"]-a[i]["score"] for i in keep]
            subset[part]["gone" if improved else "added"]=dict(n=len(keep),better=sum(v>0 for v in changes),
                worse=sum(v<0 for v in changes),tie=changes.count(0),
                p=sum((b if improved else a)[i]["main"]=="P" for i in keep),
                capped=sum((b if improved else a)[i]["ntokens"]==192 for i in keep),
                people=[data[i]["i"]+1 for i in keep],total=sum(changes))
    # Is the entire net change concentrated in one duplicated question?
    values=[int(i[-1])-int(j[-1]) for i,j in zip(later,earlier,strict=True)]
    sums={q:sum(s for s,k in zip(values,ids,strict=True) if k==q) for q in sorted(set(ids))}
    rates=[sum(s for s,k in zip(values,ids,strict=True) if k!=q)/(len(ids)-ids.count(q)) for q in sums]
    equal_q=sum(t/ids.count(q) for q,t in sums.items())/len(sums)
    return dict(pairs=diff,stable=stable,groups=groups,subsets=subset,leave_q=[min(rates),max(rates)],
        by_q=sums,equal_q=equal_q,
        agreement=[score_diffs([r[i] for r in earlier],[r[2] for r in earlier],ids) for i in range(2)])

def render(cases,dest):
    src=Path(__file__).with_name("repeat.html")
    raw=json.dumps(cases,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    raw=raw.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    out=dest/"两轮原答.html";tpl=src.read_text("utf8")
    assert tpl.count("**DATA**")==1 and not out.exists()
    out.write_text(tpl.replace("**DATA**",raw),encoding="utf8")
    return dict(template=sha(src),html=sha(out))

def run(tag,repeat):
    hidden()
    assert tag.isalnum() and repeat.isalnum()
    dest=R/tag;dest.mkdir()
    home=R/repeat
    prev=R/"localdev01";scores=R/"pairedold01"
    u,v,w=(read(t/"verified.json") for t in [home,prev,scores])
    assert sha(scores/"verified.json")==u["origin"] and sha(scores/"paired.jsonl")==w["data"]
    assert sha(prev/"verified.json")==u["first"] and sha(R/u["source"]/"lock.json")==u["review"]
    assert sha(R/v['source']/"lock.json")==v["lock"]
    modern=recover(R/u["source"]);first=recover(R/v["source"])
    assert set(modern)==set(u["records"])==set(w["groups"])
    stamps={}
    historical={}
    for pre,post in PAIRS:
        for a in (pre,post):
            f=home/(a+".jsonl")
            assert sha(f)==u["records"][a] and rows(f)==modern[a]
            f=Path(w["groups"][a]["path"])/"result/responses.jsonl"
            assert sha(f)==w["groups"][a]["answers"] and all((x["id"],x["content"])==(y["id"],y["reply"])
                for x,y in zip(rows(f),modern[a],strict=True))
        historical[pre],stamp=legacy(pre,modern[pre]);stamps.update(stamp)
        f=prev/(post+".jsonl")
        assert sha(f)==v["records"][post] and all(all(x[k]==val for k,val in z.items())
              for x,z in zip(rows(f),first[post],strict=True))
    cases=[]
    for i,(s,person) in enumerate(zip(rows(scores/"paired.jsonl"),rows(P/"dev.jsonl"),strict=True)):
        assert (s["id"],s["i"])==(person["id"],i)
        example=dict(i=i,q=s["q"],**people(person),arms={})
        for a,data in modern.items():
            row=data[i]
            assert (i,s["id"],s["q"],example["image"])==(row["i"],row["id"],row["qid"],row["image"])
            marks=[]
            if a in historical:
                if not row["image"]:
                    marks=[dict(error=z[i]["main"]=="E",label=z[i]["main"],why=z[i]["reason"]) for z in historical[a]]
            else:
                z=first[a][i]
                assert (z["id"],z["reply"])==(row["id"],row["reply"])
                marks.append(dict(error=z["error"],label=z["code"],why=chr(65+z["answer"])+" · "+z["why"]))
            marks.append(dict(error=row["error"],label=row["code"],why=chr(65+row["answer"])+" · "+row["why"]))
            example["arms"][a]=dict(score=s["values"][a],marks=marks,**{k:row[k] for k in
                    ("reply","ntokens","error","unsupported","main","code","answer","progress","transfer")})
        assert all(1<=x["score"]<=5 for x in example["arms"].values())
        cases.append(example)
    assert len(cases)==140 and len({x["q"] for x in cases})==92
    summary={post:compare(cases,pre,post) for pre,post in PAIRS}
    for pre,post in PAIRS:
        test=u["pairs"]["text"]["comparisons"][post+"-"+pre]["error"]
        z=summary[post]["pairs"]["2-1"]
        assert (z["ci"],z["gone"],z["added"])==(test["ci"],test["minus"],test["plus"])
    lines(dest/"people.jsonl",cases)
    dump(dest/"verified.json",dict(steps=0,api=0,source=sha(home/"verified.json"),files=stamps,n=len(cases),
        data=sha(dest/"people.jsonl"),script=sha(Path(__file__)),changes=summary,**render(cases,dest)))
    print({a:t["stable"] for a,t in summary.items()})

if __name__=="__main__":run(*sys.argv[1:])
