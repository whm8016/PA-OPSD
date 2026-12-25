"""Offline, paired reading of public first replies or the separate experience screen."""
from collections import Counter
from pathlib import Path
import random
import re
import sys

import numpy as np

from ..dk_joint42 import card,header,qid
from ..dk_joint42.history import archive,examine
from ..grounded42 import compare
from ..grounded42.readout import normalize,marks
from . import R, G, DEV, FIT, J, OLD, dump, lines, read, rows, sha, verify_plan
from . import baseline,fast

RULE=R/"判读约定.md"
EXTRA=R/"补充核对.md"
PREVIOUS=G/"逐份读稿约定.md"
LABELS={"control":"M2r","equal":"M2u","feedback":"M3","local":"M4"}


def public(jobs):
    from .verify import verify,check_predictions
    result={}
    original=rows(J/"baseline.jsonl")
    for name in jobs:
        if name=="archive":
            # Re-read the original words, with group identities hidden, alongside the
            # new arms. Keep a separate suffix so a new rating can never overwrite one.
            proof=read(baseline.DEST/"verified.json")["results"]
            baseline.retrieval()
            for label,source in baseline.PAST.items():
                p=baseline.readout.key(source)
                assert sha(p)==proof[label]["actual"] and label+"b" not in result
                check_predictions(rows(p),original)
                result[label+"b"]=p
            continue
        job=R/name
        assert re.fullmatch(r"(desk)?(control|equal|feedback|local)_fit[0-9]{2}",name)
        v=verify(job)
        assert v["n"]==128 and v["dev"]==140 and v["first_replayed"]
        label=LABELS[v["key"]]
        assert label not in result
        p=job/"result/responses.jsonl"
        result[label]=p
        assert sha(p)==v["sha"]
        check_predictions(rows(p),original)
    return result


def trial(jobs):
    assert len(jobs)==1
    job=R/jobs[0]
    assert re.fullmatch(r"(desk)?fast_fit[0-9]{2}",job.name)
    if job.name.startswith("desk"):
        info=fast.verify(job)
    else:
        from .remote_fast import verify
        info=verify(job)
    assert info["n"]==128 and info["active"]==87 and info["generated"]==302
    return {k:job/"result"/(k+".jsonl") for k in fast.ORDER}


def pack(panel,answers,arc,seed=42721):
    assert [x["id"] for x,y in arc]==[z["id"] for z in panel]
    assert all(len(lst)==len(panel) for lst in answers.values())
    rng=random.Random(seed)
    labels=list(answers)
    items=[]
    aliases={}
    details=[]
    for i,(base,(legacy,ev)) in enumerate(zip(panel,arc,strict=True),1):
        assert all(base[k]==legacy[k] for k in ["id","public","prediction"])
        assert ev["later"]==0
        image="image_" in header(base)
        bodies=[]
        mapping={}
        for k in rng.sample(labels,len(labels)):
            answer=answers[k][i-1]
            body=answer["content"]
            assert answer["id"]==base["id"]
            facts=examine(base,ev,body)
            details.append(dict(i=i,id=base["id"],arm=k,q=qid(base),image=image,
                   tokens=len(answer["tokens"]),empty=not body.strip(),cap=len(answer["tokens"])==192,
                   unclosed=not bool(set(answer["tokens"])&{151643,151645}),**facts))
            if body not in bodies:
                bodies.append(body)
            mapping[k]=bodies.index(body)
        assert set(mapping.values())==set(range(len(bodies)))
        aliases[str(i)]=mapping
        items.append(dict(i=i,id=base["id"],q=qid(base),image=image,current=header(base),
                      old=card(base)["可引用历史"],answers=bodies))
    return items,aliases,details


def build(tag,mode,*jobs):
    d=R/tag
    d.mkdir()
    verify_plan()
    assert mode in ("dev","fast")
    paths=(public if mode=="dev" else trial)(jobs)
    panel=rows(DEV if mode=="dev" else FIT)
    arc=archive(mode=="dev")
    raw={k:rows(p) for k,p in paths.items()}
    seed=42721+sum(ord(c) for c in tag)
    masked,key,details=pack(panel,raw,arc,seed)
    assert len(panel)==(140 if mode=="dev" else 128)
    assert sum(v["image"] for v in masked)==(54 if mode=="dev" else 46)
    lines(d/"masked.jsonl",masked)
    lines(d/"details.jsonl",details)
    dump(d/"key.json",key)
    bind=dict(rule=sha(RULE),old=sha(PREVIOUS),experience=sha(fast.POLICY),extra=sha(EXTRA),seed=seed,mode=mode,
         paths={k:str(v) for k,v in paths.items()},sources={k:sha(v) for k,v in paths.items()},
         masked=sha(d/"masked.jsonl"),details=sha(d/"details.jsonl"),key=sha(d/"key.json"),
         n=len(panel),unique=sum(len(x["answers"]) for x in masked),api=0)
    dump(d/"binding.json",bind)
    print("ready",tag,bind["n"],bind["unique"],flush=True)


def material(d):
    c=read(d/"binding.json")
    assert c["rule"]==sha(RULE) and c["old"]==sha(PREVIOUS) and c["experience"]==sha(fast.POLICY)
    assert c["masked"]==sha(d/"masked.jsonl") and c["extra"]==sha(EXTRA)
    ls=rows(d/"masked.jsonl")
    assert len(ls)==c["n"] and [x["i"] for x in ls]==list(range(1,c["n"]+1))
    return c,ls


def show(tag,start,end,all_old="short"):
    _,ls=material(R/tag)
    assert 1<=int(start)<=int(end)<=len(ls)
    for x in ls[int(start)-1:int(end)]:
        body=normalize(x["current"].split("知识点:")[0].split("]\n",1)[1])
        print(x["i"],x["q"],"图" if x["image"] else "文",body)
        for h in x["old"]:
            content=normalize(h.split("知识点:")[0].split("]\n",1)[1])
            print(h.splitlines()[0],"对" if h.endswith("正确") else "错",
                  content if all_old=="full" else content.split("A:")[0])
        for j,z in enumerate(x["answers"]):
            print(chr(97+j),normalize(z))


def legal(code,image):
    assert code and code[0] in ("I" if image else "PMUW")
    assert set(code[1:])<=set("DHOKBL") and len(set(code))==len(code)


def causes(d,vs):
    """The subtype is an annotation of the first explicit math error. It cannot change M."""
    kinds={}
    for f in sorted(d.glob("error*.tsv")):
        for row in f.read_text("utf8").splitlines():
            i,letters=row.split("\t")
            i=int(i)
            assert i not in kinds and i in vs
            keys=letters.split()
            for code,val in zip(vs[i][0],keys,strict=True):
                assert val in ({"R","C","A"} if code.startswith("M") else {"-"}),(i,val,code)
            kinds[i]=keys
    assert kinds.keys()==vs.keys()
    return kinds


def audit(d):
    c,ls=material(d)
    vs=marks(d)
    assert set(vs)==set(range(1,c["n"]+1))
    kinds=causes(d,vs)
    for x in ls:
        codes,note=vs[x["i"]]
        assert note.strip() and len(codes)==len(x["answers"]),x["i"]
        for k in codes:
            legal(k,x["image"])
    lock=dict(masked=sha(d/"masked.jsonl"),bind=sha(d/"binding.json"),
              causes={f.name:sha(f) for f in sorted(d.glob("error*.tsv"))},
              notes={f.name:sha(f) for f in sorted(d.glob("part*.tsv"))})
    if not (d/"lock.json").exists():
        dump(d/"lock.json",lock)
    assert read(d/"lock.json")==lock and c["key"]==sha(d/"key.json")
    assert c["details"]==sha(d/"details.jsonl")
    mapping=read(d/"key.json")
    details=rows(d/"details.jsonl")
    jobs={}
    for arm,path in c["paths"].items():
        assert sha(path)==c["sources"][arm]
        facts=[v for v in details if v["arm"]==arm]
        out=[]
        for x,f,raw in zip(ls,facts,rows(path),strict=True):
            i=x["i"]
            j=mapping[str(i)][arm]
            assert x["id"]==f["id"]==raw["id"] and raw["content"]==x["answers"][j]
            code=vs[i][0][j]
            out.append(dict(i=i,id=x["id"],q=x["q"],image=x["image"],code=code,note=vs[i][1],
                            masked_index=j,cause=kinds[i][j],local=baseline.record(code,f)))
        p=d/(arm+".jsonl")
        if not p.exists():
            lines(p,out)
        assert rows(p)==out
        jobs[arm]=out
    return jobs


def fast_gate(jobs):
    assert set(jobs)==set(fast.ORDER)
    info=rows(fast.LOCKED/"review.jsonl")
    assert all([v["id"] for v in cases]==[x["id"] for x in info] for cases in jobs.values())
    splits={"all":lambda x:True,"active":lambda x:x["triggered"],"off":lambda x:not x["triggered"],
            "cross":lambda x:x["cross"],"primary":lambda x:x["cross"] and x["triggered"],
            "previous_link":lambda x:x["cross"] and x["triggered"] and x["precision_hit"],
            "tag_only":lambda x:x["cross"] and x["triggered"] and not x["precision_hit"]}
    summary={}
    for subset,test in splits.items():
        take=[i for i,x in enumerate(info) if test(x)]
        if not take:
            continue
        view={k:[z[i] for i in take] for k,z in jobs.items()}
        for k in ("public","general"):
            if subset=="off":
                assert all(x["code"]==y["code"] for x,y in zip(view[k],view["lesson"],strict=True))
        desc={k:baseline.counts(z) for k,z in view.items()}
        contrast={}
        for k in ("public","general"):
            zz=baseline.interval(view["lesson"],view[k])
            if subset=="primary":
                assert len(take)==74
                d=np.array([view["lesson"][i]["local"]["grounded"]-view[k][i]["local"]["grounded"]
                            for i in range(len(take))],dtype=float)
                qs,w,den=compare.weights(tuple(z["q"] for z in view[k]))
                samples=np.einsum("ij,j->i",w,np.bincount(qs,weights=d))/den
                zz["grounded"]["simultaneous"]=np.quantile(samples,[.0125,.9875]).tolist()
            contrast[k]=zz
        summary[subset]=dict(n=len(take),descriptive=desc,relative_to=contrast)
    assert [summary[k]["n"] for k in ["all","cross","primary","active"]]==[128,104,74,87]
    blocked=[]
    for k in ("public","general"):
        if summary["primary"]["relative_to"][k]["grounded"]["simultaneous"][0]<=0:
            blocked.append(k+"_grounded")
        v=summary["all"]["relative_to"][k]
        blocked.extend(k+"_"+z for z in ("assertion","M","D") if v[z]["delta"]>0)
        if v["step"]["delta"]<0:
            blocked.append(k+"_step")
    return dict(summary=summary,eligible_for_confirmation=not blocked,failed=blocked,
                inherited=False,slow_updates=0,independent_acceptance=False)


def finish(tag):
    d=R/tag
    c,_=material(d)
    labeled=audit(d)
    counts={k:baseline.counts(v) for k,v in labeled.items()}
    meta=dict(results=counts,lock=sha(d/"lock.json"),source=sha(d/"binding.json"),
              hashes={k:sha(d/(k+".jsonl")) for k in labeled},api=0)
    if c["mode"]=="fast":
        meta["experience"]=fast_gate(labeled)
    else:
        data={**baseline.retrieval(),**labeled}
        meta["paired"]={a+"_"+b:baseline.interval(data[a],data[b])
                        for a in labeled for b in data if a!=b}
    if not (d/"verified.json").exists():
        dump(d/"verified.json",meta)
    assert read(d/"verified.json")==meta
    print(counts)


if __name__=="__main__":
    action,tag,*args=sys.argv[1:]
    assert re.fullmatch(r"[a-z]+[0-9]+",tag)
    {"show":show,"build":build,"finish":finish}[action](tag,*args)
