"""Materialise age-safe learner states, then attach past-event outcomes in a separate table."""
import re
from collections import Counter,defaultdict
import numpy as np
from .common import public, data, dump, lines, checked, FOLDS, KNOWN, sha, fold, MONTHS
from .state import build, event, valid, select_donor, swap, encode
from .structure import extract

def components(items):
    """Union equal masked templates and very close masked stems before assigning the item fold."""
    parent={q:q for q in items}
    def find(a):
        while parent[a]!=a:
            parent[a]=parent[parent[a]]
            a=parent[a]
        return a
    template_first={}
    by_token=defaultdict(set)
    tokens={}
    for q,r in sorted(items.items()):
        t=r["template"]
        if t in template_first:
            parent[q]=find(template_first[t])
            continue
        template_first[t]=q
        text=re.sub(r"\d+(?:\.\d+)?","#",r["body"])
        grams=set(text[j:j+3] for j in range(len(text)-2))
        common=Counter(j for g in grams for j in by_token[g])
        for j,n in common.items():
            if n>=8 and n>=0.80*(len(grams)+tokens[j]-n):
                a,b=sorted((find(q),find(j)))
                parent[b]=a
        tokens[q]=len(grams)
        for g in grams:by_token[g].add(q)
    groups=defaultdict(list)
    for q in parent:groups[find(q)].append(q)
    out={}
    for members in groups.values():
        t=min(items[q]["template"] for q in members)
        splits={items[q]["split"] for q in members}
        part="anchor" if "anchor" in splits else ("audit" if splits=={"audit"} else "design")
        for q in members:out[q]=dict(cluster=t,fold=fold(t),split=part)
    # Do not thin unrelated history. Only groups containing a candidate target can be held out.
    active={out[q]["cluster"] for q,r in items.items() if r["group"]!="other"}
    for z in out.values():
        if z["cluster"] not in active:z["fold"]=-1
    return out

def prepared_history(rows,items,clusters,student_fold,smoke=False):
    meta=[]
    labels=[]
    features=[]
    controls=[]
    source=[]
    skipped=Counter()
    for i,(pub,cur,h) in enumerate(rows):
        seq=[event(x,j) for j,x in enumerate(h,1)]
        seen=set()
        for j,v in enumerate(seq):
            q=v.q
            if q in seen:
                skipped["repeat"]+=1
                continue
            seen.add(q)
            if items[q]["group"]=="other":
                skipped["outside"]+=1
                continue
            now=event(h[j],j+1,hidden=True)
            old=valid(now,seq[:j])
            serial=len(meta)
            cluster=clusters[q]
            # Use the full valid prefix at inference; remove all held target clusters from every training history.
            variants=[build(now,old,check=(serial%73==0 or smoke))]
            for k in range(5):
                if k==cluster["fold"]:
                    variants.append(variants[0]) # never used for fitting on fold k
                else:
                    subset=[x for x in old if clusters[x.q]["fold"]!=k]
                    variants.append(build(now,subset,check=(serial%67==0)))
            v0=variants[0]
            features.append([x["hist"]+x["structure"]+x["counts"]+x["smooth"]+x["recent"] for x in variants])
            row=dict(index=serial,student=i+1,id=pub["sample_id"],student_fold=student_fold[i],
                     q=q,template=items[q]["template"],stratum=items[q]["group"],pos=j+1,date=now.date.isoformat(),
                     month=now.date.strftime("%Y-%m"),**cluster,
                     supported=bool(v0["detail"]),same_day=any(x.date.date()==now.date.date() and
                     any(x.pos==e["pos"] for e in v0["detail"]) for x in old),
                     nearest=min((d["days"] for d in v0["detail"]),default=None),no_history=not old,
                     ties=j-len(old),detail=v0["detail"])
            meta.append(row)
            labels.append(dict(index=serial,student=i+1,q=q,pos=j+1,y=v.ok))
            controls.append(dict(index=serial,student=i+1,q=q,date=row["date"],runs=v0["runs"]))
            source.append(dict(index=serial,student=i+1,positions=[x.pos for x in old],
                               by_fold=[clusters[x.q]["fold"] for x in old],held_omit=cluster["fold"]))
        if (i+1)%50==0:print("learners",i+1,"targets",len(meta))
    assert len(meta)+sum(skipped.values())==len(rows)*199
    dims={x:len(v0[x]) for x in ("hist","structure","counts","smooth","recent")}
    return meta,labels,features,controls,source,dims,skipped

def controls_for(controls):
    pools=defaultdict(list)
    results=[None]*len(controls)
    for r in sorted(controls,key=lambda x:(x["date"],x["index"])):
        earlier=[z for z in pools[r["q"]] if z["date"]<r["date"]]
        donor=select_donor(earlier,r["runs"],r["student"])
        updated=swap(r["runs"],donor["runs"]) if donor else r["runs"]
        if donor:
            assert r["student"]!=donor["student"] and r["q"]==donor["q"] and r["date"]>donor["date"]
            assert [len(b["y"]) for b in r["runs"]]==[len(b["y"]) for b in updated]
        counts,sm=encode(updated)
        results[r["index"]]=dict(index=r["index"],donor=donor["index"] if donor else None,
                                 changed=encode(updated)!=encode(r["runs"]),v=counts+sm)
        pools[r["q"]].append(r)
    return results

def run(out,inventory,freeze,mode):
    assert mode in ("smoke","full")
    lock=data.read_json(checked(freeze,"lock.json"))
    for module,digest in lock["codes"].items():assert data.digest(out/"code"/(module+".py"))==digest
    items={x["q"]:x for x in data.read_jsonl(checked(inventory,"items.jsonl"))}
    rows=public()
    folds=data.read_json(FOLDS)["folds"]
    student_fold={i:g for g,(tr,te) in enumerate(folds) for i in te}
    assert len(student_fold)==420
    clusters=components(items)
    dump(out/"clusters.json",clusters)
    if mode=="smoke":rows=rows[:8]
    for q,r in items.items():assert r["template"] and extract(r["body"]).record()
    meta,labels,features,controls,source,dims,skipped=prepared_history(rows,items,clusters,student_fold,mode=="smoke")
    lines(out/"samples.jsonl",meta)
    lines(out/"prefix.jsonl",source)
    np.save(out/"features.npy",np.asarray(features,dtype=np.float64),allow_pickle=False)
    lines(out/"controls.jsonl",controls_for(controls))
    lines(out/"outcomes.jsonl",labels)
    info=dict(mode=mode,dims=dims,feature_order=list(dims),events=len(rows)*199,targets=len(meta),excluded=skipped,
        months=Counter(r["month"] for r in meta),part=Counter(r["split"] for r in meta),
        supported=sum(r["supported"] for r in meta),folds=data.digest(FOLDS),inventory=lock["inventory"],
        eval_n=sum(r["month"] in MONTHS for r in meta),clusters=len({r["cluster"] for r in meta}),
        no_history=sum(r["no_history"] for r in meta),empty_clock=sum(r["ties"]>0 for r in meta))
    dump(out/"counts.json",info)
    print(info)
