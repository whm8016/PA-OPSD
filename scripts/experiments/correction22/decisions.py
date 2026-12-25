"""Read-only trace of all 128 invitations, including non-candidates and prefixes rejected on review."""
from collections import Counter
import re,sys,statistics
from . import R,P,read,rows,dump,lines,sha,hidden,ARMS,card,qid
from .approval import judgment
from .panel import get_plan
from .edit import evaluate

def proposal(x,e):
    raw=e["text"][e["span"]["chars"][0]:]
    old=[t.splitlines()[0][1:-1] for t in card(x)["可引用历史"]]
    refs={qid(x),*old}
    numbers=re.findall(r"(?<!\d)\d{2,}(?!\d)",raw)
    bare=sorted(set(numbers)&refs)
    over=dict(fix_long=len(raw)>65,note_long=len(e["why"])>55,
              bare_possible=bool(bare),join_duplicate=bool(re.search(r"([，。；？！：])\1",e["text"])))
    k=e["k"];l,h=e["quote"]["tokens"]
    assert k<h
    return dict(quote=e["quote"]["quote"],type=e["type"],k=k,first=l,past=h,overlap=l<=k<h,
        distance=max(0,l-k),exact=e["quote"]["exact_edges"],match=bare,**over,fix_length=len(raw),
        note_length=len(e["why"]),fix=raw,note=e["why"])

def audit(folder,technical=False):
    ck=read(folder/"verified.json")
    assert ck["smoke"]==technical and ck["key"] in ARMS and ck["detail"]==sha(folder/"detail.jsonl")
    fit=rows(P/"fit.jsonl")
    assert get_plan()["fit"]==[x["id"] for x in fit]
    records=[]
    details=rows(folder/"detail.jsonl")
    for step in range(1,ck["steps"]+1):
        d=folder/"live"/f"{step:02d}"
        tasks=read(d/"tasks.json")
        reviews=read(d/"reviews.json")
        pact=read(d/"reply.json")["answers"]
        assert read(d/"sent.json")["accepted"]==sum(c["accepted"] for c in pact)
        for t,r,c in zip(tasks,reviews,pact,strict=True):
            i=len(records)
            x=fit[i];v=r["outcome"];raw=details[i]
            assert x["id"]==raw["id"]==t["id"] and i==t["i"] and t["qid"]==qid(x)
            assert t["binding"]==c["binding"]==raw["binding"] and c["review"]==r["key"]
            decision=judgment(t,r)
            assert c["category"]==decision["category"]==raw["category"]
            assert c["accepted"]==decision["accept"]==raw["accepted"]
            row=dict(arm=ck["key"],i=i,q=qid(x),key=r["key"],step=step,image="image_" in x["public"][-1]["content"].split("知识点:")[0],
                decision=v["decision"],accepted=c["accepted"],verdict=c["category"],reason=v.get("reason",""),
                ce=raw["ce"],kl=raw["kl"],issue=[],proposal=None)
            claim=R/"review"/r["claim"] if r.get("claim") else None
            if claim and claim.with_suffix(".json").is_file():
                response=claim.with_suffix(".json")
                assert sha(claim)==r["sha"] and sha(response)==r["reply"]
                info=read(response)
                row.update(finish=info["choices"][0]["finish_reason"],tokens=info["usage"]["completion_tokens"],
                           api_sequence=read(claim)["seq"])
                if row["decision"]=="length":
                    assert row["finish"]!="stop"
                    if row["finish"]!="length":row["decision"]="other_nonstop"
            if v["decision"]=="candidate":
                assert evaluate(t,r["body"])==v
                n=read(R/"rationales"/(r["key"]+".json"))
                assert (n["category"],n["binding"],n["key"],n["i"])==(c["category"],c["binding"],r["key"],i)
                row.update(reason=n["rationale"],proposal=proposal(x,v["edit"]))
                assert row["proposal"]["fix"]==v["raw"]["fix"]
                row["issue"]=[k for k in ("fix_long","note_long","bare_possible","join_duplicate") if row["proposal"][k]]
            records.append(row)
    assert len(records)==len(details)==ck["fit"]==(4 if technical else 128)
    return records

def digest(items):
    proposals=[x for x in items if x["proposal"]]
    accepted=[x for x in proposals if x["accepted"]]
    def stage(ls):
        pc=[x["proposal"] for x in ls]
        return dict(n=len(ls),types=dict(Counter(t["type"] for t in pc)),q=len(set(x["q"] for x in ls)),
            inside=sum(t["overlap"] for t in pc),exact_quote=sum(t["exact"] for t in pc),
            before=sum(t["distance"]>0 for t in pc),
            median_lead=statistics.median(t["distance"] for t in pc) if pc else None,
            flags=dict(Counter(k for x in ls for k in x["issue"])),
            ids=[x["i"] for x in ls if x["issue"]])
    by_type={}
    for t in sorted({x["proposal"]["type"] for x in proposals}):
        ls=[x for x in proposals if x["proposal"]["type"]==t]
        by_type[t]=dict(n=len(ls),outcomes=dict(Counter(x["verdict"] for x in ls)),
           accepted=sum(x["accepted"] for x in ls),inside=sum(x["accepted"] and x["proposal"]["overlap"] for x in ls))
    return dict(n=len(items),reply=dict(Counter(x["decision"] for x in items)),
        verdict=dict(Counter(x["verdict"] for x in proposals)),
        invalid=dict(Counter(x["reason"] for x in items if x["decision"]=="invalid")),
        finish=dict(Counter(x.get("finish","no_response") for x in items)),
        candidates=stage(proposals),accepted=stage(accepted),by_type=by_type)

def report(tag,labels):
    dest=R/tag;dest.mkdir()
    all_rows=[];stats={}
    tech="_smoke" in labels[0]
    assert len(labels)==3
    for label in labels:
        assert re.fullmatch(r"(ce|kl|mix)_(smoke|fit)[0-9]+",label)
        ls=audit(R/label,tech)
        k=ls[0]["arm"]
        assert k not in stats
        stats[k]={mode:digest([r for r in ls if val is None or r["image"]==val]) for mode,val in
                  (("all",None),("text",False),("image",True))}
        lines(dest/(k+".jsonl"),ls)
        all_rows.extend(ls)
        print(label,stats[k]["all"]["reply"],stats[k]["all"]["accepted"])
    assert set(stats)==set(ARMS)
    unique={x["key"]:x for x in all_rows}
    dump(dest/"verified.json",dict(technical=tech,api=0,steps=0,
        jobs={n:sha(R/n/"verified.json") for n in labels},
        paths={k:sha(dest/(k+".jsonl")) for k in stats},stats=stats,
        unique=len(unique),events=len(all_rows),total=digest(all_rows)))

if __name__=="__main__":
    hidden()
    assert sys.argv[1].isalnum()
    report(sys.argv[1],sys.argv[2:])
