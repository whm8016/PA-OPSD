"""Blind coding of continuation snippets, retaining the complete panel and every non-trigger."""
from collections import Counter
from pathlib import Path
import random
import re
import sys
from . import R,P,SRC,read,rows,lines,dump,sha,hidden,header
from . import grow
from .wording import changes

PLAN=R/"growplan02"
PIN="32b82d75fe2acd1d03ff8f9316cb836664e475176339f868e6d327dc0d7fc3f5"
KEYS=(*grow.TEACH,*grow.STUD)
PAIRS=[("rule","neutral"),("review","neutral"),("mix","base"),("ce","base"),("kl","base")]
SEED=4212822


def policies():
    mapping={}
    for line in grow.SPEC.read_text("utf8").splitlines():
        if not re.match(r"^\|\d+",line):continue
        _,names,criterion,end=line.split("|")
        assert not end and criterion
        for j in names.split("、"):
            assert int(j)-1 not in mapping
            mapping[int(j)-1]=criterion
    assert len(mapping)==22 and set(mapping)=={r["i"] for r in rows(PLAN/"paths.jsonl") if r["local"]}
    return mapping


def view_group(texts,rng):
    codes=list(dict.fromkeys(texts[a] for a in KEYS))
    rng.shuffle(codes)
    return codes,{k:codes.index(v) for k,v in texts.items()}


def bundle(job):
    assert re.fullmatch("grow_fit[5-9][0-9]",job.name)
    assert sha(PLAN/"verified.json")==PIN
    spec=read(PLAN/"verified.json")
    assert spec["rows"]==sha(PLAN/"paths.jsonl") and spec["inputs"]==grow.sources()
    v=read(job/"verified.json")
    assert v["plan"]==PIN and v["paired"]==22 and v["repeated"]==26 and v["segments"]==684
    assert v["raw"]==sha(job/"result/generated.jsonl") and v["data"]==sha(job/"responses.jsonl")
    assert v["study"]==spec["inputs"] and v["forward"]==128 and v["fit"]==v["api"]==v["steps"]==0
    assert sha(job/"verified.json")==read(job/"review.json")["summary"]
    before=rows(PLAN/"paths.jsonl")
    data=grow.inspect_records(before,rows(job/"result/generated.jsonl"))
    assert data==rows(job/"responses.jsonl")
    source=grow.R/"cueplan01"
    assert sha(source/"labels.jsonl")==read(source/"verified.json")["labels"]
    assert sha(grow.D/"people.jsonl")==read(grow.D/"verified.json")["rows"]
    assert sha(P/"fit.jsonl")==grow.get_plan()["source"]["fit.jsonl"]
    main=rows(source/"labels.jsonl")
    info=rows(grow.D/"people.jsonl")
    criteria=policies()
    by_id={(x["i"],x["arm"]):x for x in data}
    rng=random.Random(SEED)
    masks,raw=[],[]
    for t,l,r,s in zip(before,main,info,rows(P/"fit.jsonl"),strict=True):
        i=t["i"]
        assert i==l["i"]==r["i"] and l["id"]==t["id"]==s["id"]
        ans={a:by_id[(i,a)] for a in grow.expected(t["local"])}
        item=dict(i=i,q=t["q"],image=l["image"],group=r["group"],answers=ans)
        if t["local"]:
            p=grow.engine().decode(t["prefix"])
            assert p==l["local"]["retained"]
            vals,index=view_group({a:z["text"] for a,z in ans.items()},rng)
            item.update(criterion=criteria[i],prefix=p,index=index,new=l["local"]["new"],old=l["local"]["old"])
            masks.append(dict(i=i,q=t["q"],question=header(s),prefix=p,criterion=criteria[i],values=vals))
        else:
            assert tuple(ans)==("active",*grow.STUD) and r["group"]=="none"
        raw.append(item)
    rng.shuffle(masks)
    for i,v in enumerate(masks,1):v["n"]=i
    assert len(raw)==128 and len(masks)==22 and len(by_id)==684
    pins=dict(job=job.name,plan=PIN,code=sha(Path(__file__)),summary=sha(job/"verified.json"),
              protocol=grow.SPEC_PIN,seed=SEED,unique=sum(len(x["values"]) for x in masks))
    return masks,raw,pins


def prepare(folder,job):
    folder.mkdir()
    masks,raw,meta=bundle(job)
    (folder/"notes").mkdir()
    lines(folder/"masked.jsonl",masks)
    dump(folder/"setup.json",dict(**meta,masked=sha(folder/"masked.jsonl"),api=0,steps=0))
    print("masked",len(masks),meta["unique"])


def read_mask(folder):
    meta=read(folder/"setup.json")
    assert meta["protocol"]==sha(grow.SPEC)==grow.SPEC_PIN and sha(Path(__file__))==meta["code"]
    assert sha(folder/"masked.jsonl")==meta["masked"]
    cards=rows(folder/"masked.jsonl")
    old=[z for f in sorted((folder/"notes").glob("*.jsonl")) for z in rows(f)]
    for i,z in enumerate(old):assert z["n"]==cards[i]["n"]==i+1 and z["n"]<=22
    return cards,old


def parse(line,cards,n):
    a,b=line.strip().split(maxsplit=1)
    assert re.fullmatch("[PEU]+",a) and 1<=n<=len(cards)
    reasons=b.strip().split("|")
    assert len(a)==len(cards[n-1]["values"])==len(reasons) and all(len(t.strip())>=3 for t in reasons)
    return dict(n=n,marks=a,reasons=reasons)


def mark(folder,n,text):
    cards,old=read_mask(folder)
    assert not (folder/"lock.json").exists() and n==len(old)+1
    more=[parse(line,cards,i) for i,line in enumerate(text.strip().splitlines(),n)]
    assert more
    lines(folder/"notes"/f"{n:02d}.jsonl",more)
    print("marked",n,more[-1]["n"])


def lock(folder):
    cards,x=read_mask(folder)
    assert len(cards)==len(x)==22
    for z in x:assert parse(z["marks"]+" "+"|".join(z["reasons"]),cards,z["n"])==z
    lines(folder/"marked.jsonl",x)
    dump(folder/"lock.json",dict(reviewer="Codex",purpose="posthoc",setup=sha(folder/"setup.json"),
        marks=sha(folder/"marked.jsonl"),api=0,steps=0))
    print("locked",sum(len(z["marks"]) for z in x))


def stats(whole,subset):
    ids={x["i"] for x in subset}
    assert len(ids)==len(subset)
    order=[x["q"] for x in subset]
    table={}
    for a in KEYS:
        logs=[x["answers"][a] for x in subset]
        codes=Counter(z["mark"] for z in logs)
        assert sum(codes[k] for k in "PEU")==len(order)
        hits=[z for z in logs if z["match"]]
        table[a]=dict(correct=codes["P"],error=codes["E"],unresolved=codes["U"],selected=len(hits),
            also=sum(z["mark"]=="P" for z in hits),other=sum(not z["match"] and z["mark"]=="P" for z in logs),
            hit_error=sum(z["mark"]=="E" for z in hits),hit_unknown=sum(z["mark"]=="U" for z in hits),
            empty=sum(z["empty"] for z in logs),stop=sum(z["stop"] for z in logs))
        assert table[a]["correct"]==table[a]["also"]+table[a]["other"]
    def contrast(a,b):
        def test(arm,x):return x["i"] in ids and x["answers"][arm]["mark"]=="P"
        def compare(z):return changes([test(a,r) for r in z],[test(b,r) for r in z],[r["q"] for r in z])
        conditional,full=compare(subset),compare(whole)
        assert all(conditional[k]==full[k] for k in ("plus","minus"))
        return dict(conditional=conditional,whole=full)
    return dict(n=len(ids),questions=len(set(order)),by=table,delta={a+"-"+b:contrast(a,b) for a,b in PAIRS})


def result(folder,dest):
    dest.mkdir()
    seal=read(folder/"lock.json")
    assert seal["setup"]==sha(folder/"setup.json") and seal["marks"]==sha(folder/"marked.jsonl")
    cards,marks=read_mask(folder)
    assert marks==rows(folder/"marked.jsonl") and len(marks)==22
    meta=read(folder/"setup.json")
    masks,allpeople,pins=bundle(R/meta["job"])
    assert cards==masks and all(meta[k]==v for k,v in pins.items())
    for x,y in zip(cards,marks,strict=True):
        p=allpeople[x["i"]]
        assert p["i"]==x["i"] and x["n"]==y["n"]
        for a,z in p["answers"].items():
            loc=p["index"][a]
            assert x["values"][loc]==z["text"]
            z.update(match=z["first"]==p["new"],mark=y["marks"][loc],why=y["reasons"][loc])
    groups={k:[x for x in allpeople if x["group"]==k] for k in ("arithmetic","other","none")}
    groups["all"]=[x for x in allpeople if x["group"]!="none"]
    groups["text"]=[x for x in groups["all"] if not x["image"]]
    assert [len(groups[k]) for k in ("all","arithmetic","other","text","none")]==[22,8,14,19,106]
    result={k:stats(allpeople,g) for k,g in groups.items() if k!="none"}
    assert all(sum(result[k]["by"][a]["correct"] for k in ("arithmetic","other"))==
               result["all"]["by"][a]["correct"] for a in KEYS)
    lines(dest/"people.jsonl",allpeople)
    dump(dest/"verified.json",dict(**pins,lock=sha(folder/"lock.json"),blind=folder.name,
          people=sha(dest/"people.jsonl"),stats=result,pool=128,not_targeted=106,segments=684,api=0,fit=0,forward=0,steps=0))
    print("scored",22,128,result["all"]["by"])


if __name__=="__main__":
    action,tag,*opts=sys.argv[1:]
    assert re.fullmatch(r"growblind\d+",tag)
    folder=R/tag
    if action=="mark":mark(folder,int(opts[0]),sys.stdin.read())
    elif action=="lock":lock(folder)
    else:
        hidden()
        if action=="prepare":prepare(folder,R/opts[0])
        elif action=="result":
            assert re.fullmatch(r"growcheck\d+",opts[0])
            result(folder,R/opts[0])
        else:raise ValueError(action)
