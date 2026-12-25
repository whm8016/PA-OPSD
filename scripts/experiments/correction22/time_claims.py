"""Find a narrowly defined deictic phrase in teaching text. No changes to review or scores."""
import re,sys
from pathlib import Path
from . import R,P,ARMS,sha,dump,read,rows,lines,card,header,qid,hidden
from .transfer import when
from .panel import get_plan

SPEC=R/"时间断言.md"
RECENT=re.compile("刚刚|刚才")
END=re.compile("[，,。！!?？；;：:、\n\r]")
REF=re.compile(r"\[([0-9]+)\]")

def index(history,now):
    latest={}
    for h in history:
        key=re.fullmatch(r"\[(\d+)\]",h.splitlines()[0])[1]
        seconds=int((now-when(h)).total_seconds())
        assert seconds>0
        latest[key]=min(seconds,latest.get(key,seconds))
    return latest

def mentions(text,available):
    out=[]
    for m in RECENT.finditer(text):
        body=END.split(text[m.end():],maxsplit=1)[0][:28]
        refs=list(REF.finditer(body))
        if not refs:continue
        codes=[p[1] for p in refs]
        age=available.get(codes[0]) if len(codes)==1 else None
        out.append(dict(start=m.start(),end=m.end()+refs[-1].end(),original=m[0]+body,
              qid=codes,seconds=age,unresolved=age is None,flag=age is not None and age>=86400))
    return out

def row(x,i,raw,source):
    h=header(x)
    latest=index(card(x)["可引用历史"],when(h))
    matches=mentions(raw,latest)
    return dict(i=i,q=qid(x),source=source,word=bool(RECENT.search(raw)),explicit=bool(matches),
        unresolved=any(z["unresolved"] for z in matches),available=any(not z["unresolved"] for z in matches),
        risk=any(z["flag"] for z in matches),matches=matches)

def totals(ls):
    return dict(n=len(ls),**{k:sum(t[k] for t in ls) for k in ("word","explicit","unresolved","available","risk")})

def backup(job,raw):
    data=job/"payload/fit.jsonl"
    assert sha(data)==read(job/"payload/bind.json")["sha"]["fit.jsonl"]
    manifest=R/"demoaudit01"
    assert sha(manifest/"targets.jsonl")==read(manifest/"verified.json")["raw"]
    aligned=[]
    for x,y,t in zip(raw,rows(data),rows(manifest/"targets.jsonl"),strict=True):
        assert y["i"]==t["i"]==len(aligned) and y["id"]==x["id"]==t["id"]
        assert all(x[k]==y[k] for k in ("public","prediction","teacher"))
        assert y["content"]==t["reply"]
        aligned.append(y)
    return aligned

def load_fit(job,ok,model):
    from .decisions import audit
    from .edit import draft
    v=read(job/"verified.json")
    assert v["key"]==model and v["fit"]==128 and v["steps"]==32
    assert backup(job,rows(P/"fit.jsonl"))==ok
    assert sha(job/"result/rollouts.jsonl")==read(job/"returned.json")["files"]["result/rollouts.jsonl"]
    info=[]
    for i,(x,u,p) in enumerate(zip(ok,rows(job/"result/rollouts.jsonl"),audit(job),strict=True)):
        d=job/"live"/f"{i//4+1:02d}"
        t=read(d/"tasks.json")[i%4]
        r=read(d/"reviews.json")[i%4]
        assert t["id"]==u["id"]==x["id"] and p["i"]==i
        assert p["key"]==r["key"] and p["accepted"]==u["accepted"]
        text=t["draft"]["content"]
        assert draft(u["tokens"])["content"]==text
        item=row(x,i,text,model)
        item.update(accepted=u["accepted"],verdict=p["verdict"])
        if p["proposal"]:
            e=r["outcome"]["edit"]
            pos=e["span"]["chars"][0]
            assert e["text"][:pos]==text[:pos] and e["text"][pos:]==p["proposal"]["fix"]
            retained=[m for m in item["matches"] if m["end"]<=pos and m["flag"]]
            revised=row(x,i,e["text"],model)
            item.update(revised=revised,splice_start=pos,old_reference_before_splice=bool(retained))
        info.append(item)
    return info

def run(dest,train,dev):
    assert dest.name.isalnum()
    dest.mkdir()
    plan=get_plan()
    raw=rows(P/"fit.jsonl")
    assert [x["id"] for x in raw]==plan["fit"]
    raw=backup(R/train[0],raw)
    groups={"backup":[row(x,i,x["content"],"backup") for i,x in enumerate(raw)]}
    inputs={"fit":sha(P/"fit.jsonl"),"actual":sha(R/train[0]/"payload/fit.jsonl"),
        "script":sha(Path(__file__)),"criteria":sha(SPEC)}
    summaries={}
    for label in train:
        k=re.fullmatch("(ce|kl|mix)_fit[0-9]+",label)[1]
        assert k not in groups
        ls=load_fit(R/label,raw,k)
        groups[k]=ls
        c=[x for x in ls if "revised" in x]
        summaries[k]=dict(candidate=len(c),original=totals(c),revised=totals([x["revised"] for x in c]),
           retained=sum(x["old_reference_before_splice"] for x in c),
           still_before=sum(x["old_reference_before_splice"] and x["revised"]["risk"] for x in c),
           refused_P=sum(x["revised"]["risk"] and x["verdict"]=="P" for x in c),
           accepted=totals([x["revised"] for x in c if x["accepted"]]))
        inputs[k]=sha(R/label/"verified.json")
    assert set(summaries)==set(ARMS)
    if dev:
        d=R/dev
        m=read(d/"verified.json")
        assert m["mode"]=="dev" and m["lock"]==sha(R/m["source"]/"lock.json")
        assert set(m["records"])==set(ARMS)|{"sft"}
        assert set(train)==set(read(R/m["source"]/"verified.json")["labels"])
        examples=rows(P/"dev.jsonl")
        assert len(examples)==140 and [x["id"] for x in examples]==plan["dev"]
        inputs["dev"]=sha(d/"verified.json")
        for a,h in m["records"].items():
            f=d/(a+".jsonl")
            assert sha(f)==h
            ls=[]
            for i,(x,v) in enumerate(zip(examples,rows(f),strict=True)):
                assert x["id"]==v["id"] and v["i"]==i
                z=row(x,i,v["reply"],a)
                z["blind"]=v["code"]
                ls.append(z)
            groups["dev_"+a]=ls
    hashes={}
    for k,ls in groups.items():
        f=dest/(k+".jsonl")
        lines(f,ls);hashes[k]=sha(f)
    result=dict(inputs=inputs,rows=hashes,totals={k:totals(v) for k,v in groups.items()},
        proposals=summaries,threshold_seconds=86400,api=0,steps=0)
    dump(dest/"verified.json",result)
    print(result["totals"],result["proposals"])

if __name__=="__main__":
    hidden()
    tag,*opts=sys.argv[1:]
    assert len(opts) in (3,4)
    run(R/tag,opts[:3],opts[3] if len(opts)==4 else None)
