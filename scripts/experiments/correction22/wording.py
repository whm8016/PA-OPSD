"""Read-only, post-hoc audit of wording, first-turn guidance and EOS on the fixed panels."""
from collections import defaultdict
import statistics as st
import sys
from . import R,PREV,ARMS,sha,read,rows,dump,lines,qid,P,hidden
from .four import align_sources,OLD
from .initial import original,align
from .readback import recover
from .grade import fit_jobs
from .panel import get_plan
from .verify import checked_norm
from ..expert21 import engine,EOS
from ..dk_teacher128.compare import bootstrap

NOTE=R/"首句和教学动作.md"
WORDS=("你之前做过一道","小同学","说明你","已经掌握","刚才")
ARMS_DEV=("sft","mix","ce","kl")
ITEMS=("error","progress","direct","unsupported","process","finish","guided","guided_end","transfer_step",
       "transfer_end","process_only","lead_process","explained_process","non_specific")
PAIRS=(("ce","sft"),("mix","ce"),("kl","ce"),("mix","sft"),("kl","sft"))

def phrases(msg,begin=0):
    """Exact spans only, excluding context-only and boundary-crossing strings."""
    assert 0<=begin<=len(msg)
    left=len(msg)-len(msg.lstrip())
    return {w:(left>=begin and msg.startswith(w,left)) if i<2 else w in msg[begin:] for i,w in enumerate(WORDS)}

def by_person(x):
    flags=phrases(x["reply"])
    assert not x["progress"] or not (x["direct"] or x["error"] or x["uncertain"])
    assert not x["transfer"] or not x["unsupported"]
    finish=not x["truncated"] and not x["empty"]
    ok=x["progress"] and not x["unsupported"]
    step=x["progress"] and x["transfer"]
    return dict(**{k:x[k] for k in ITEMS[:5]},**flags,finish=finish,guided=ok,guided_end=ok and finish,
        transfer_step=step,transfer_end=step and finish,process_only=x["process"] and not (x["flip"] or x["elsewhere"]),
        lead_process=x["process"] and flags[WORDS[0]],explained_process=x["process"] and flags["说明你"],
        non_specific=ok and finish and not step)

def counts(ls,keys=WORDS):
    return dict(n=len(ls),**{k:sum(int(x[k]) for x in ls) for k in keys})

def changes(a,b,qs):
    assert len(a)==len(b)==len(qs) and qs
    vals=[int(x)-int(y) for x,y in zip(a,b,strict=True)]
    by=defaultdict(list)
    for v,q in zip(vals,qs,strict=True):by[q].append(v)
    n=len(vals);total=sum(vals)
    means=[(total-sum(s))/(n-len(s)) for s in by.values() if len(s)<n]
    return dict(n=n,questions=len(by),plus=vals.count(1),minus=vals.count(-1),equal=vals.count(0),
                diff=total/n,ci=bootstrap(vals,qs),equal_question=st.mean(st.mean(t) for t in by.values()),
                leave_one_out=[min(means),max(means)] if means else None)

def stats(group,extended=True):
    assert len({x["i"] for x in group})==len(group)
    qs=[x["q"] for x in group]
    tables={a:[r["answers"][a] for r in group] for a in ARMS_DEV}
    ks=ITEMS+WORDS
    summary={k:counts(v,ks) for k,v in tables.items()}
    tables_out={}
    if extended:
        for a,b in PAIRS:
            tables_out[a+"-"+b]={k:changes([t[k] for t in tables[a]],[t[k] for t in tables[b]],qs)
                                  for k in ("guided_end","transfer_end","error","process")}
    return dict(n=len(group),questions=len(set(qs)),arms=summary,delta=tables_out)

def deployed(folder,fits):
    cfg=read(folder/"verified.json");blind=R/cfg["source"]
    assert cfg["mode"]=="dev" and sha(blind/"lock.json")==cfg["lock"]
    table=recover(blind);initial,sig=original()
    assert sig==cfg["initial"] and cfg["answers"]=={a:sha(job/"result/responses.jsonl") for a,job in fits.items()}
    raw={a:rows(folder/(a+".jsonl")) for a in ARMS_DEV}
    assert cfg["records"]=={a:sha(folder/(a+".jsonl")) for a in ARMS_DEV}
    for arm,ls in raw.items():
        base=initial if arm=="sft" else rows(fits[arm]/"result/responses.jsonl")
        for x,y,t in zip(ls,table[arm],base,strict=True):
            assert all(x[k]==v for k,v in y.items()) and x["id"]==t["id"] and x["reply"]==t["content"]
            assert x["ntokens"]==len(t["tokens"]) and x["truncated"]==x["flags"]["truncated"]
    cf=R/"cards03/dev.jsonl"
    assert sha(cf)==read(cf.parent/"verified.json")["panel"]["dev"]["hash"]
    records=[]
    for i,(p,c) in enumerate(zip(rows(P/"dev.jsonl"),rows(cf),strict=True)):
        z={k:v[i] for k,v in raw.items()}
        assert all((x["id"],x["i"],x["qid"],x["image"])==(p["id"],i,c["q"],c["image"]) for x in z.values())
        assert i==c["i"] and c["q"]==qid(p)
        records.append(dict(i=i,q=c["q"],visible=c["visible"],image=c["image"],answers={a:by_person(t) for a,t in z.items()}))
    assert len(records)==140 and len({x["q"] for x in records})==92
    cuts=dict(all=records,text=[x for x in records if not x["image"]],image=[x for x in records if x["image"]],
              no_card=[x for x in records if not x["visible"]])
    assert [len(v) for v in cuts.values()]==[140,86,54,4]
    for key in ("all","text"):
        cuts["finish_"+key]=[x for x in cuts[key] if all(t["finish"] for t in x["answers"].values())]
    report={k:stats(ls,k in ("all","text")) for k,ls in cuts.items()}
    for key in ("all","text","image"):
        for arm,z in report[key]["arms"].items():
            ref=cfg["counts"][key]["arms"][arm]
            assert z["n"]==cfg["counts"][key]["n"] and all(z[t]==ref[t] for t in ITEMS[:5])
            assert z["guided_end"]==z["transfer_end"]+z["non_specific"]
    return records,report

def targets(jobs,audit):
    meta=read(audit/"verified.json")
    assert sha(audit/"targets.jsonl")==meta["raw"] and sha(R/meta["source"]/"lock.json")==meta["audit"]
    backup=rows(audit/"targets.jsonl")
    assert len(backup)==128
    forms=defaultdict(list);evidence=[]
    for x in backup:forms["backup"].append(phrases(x["reply"]))
    for key in ("ce","mix","kl"):
        job=jobs[key]
        v=read(job/"verified.json");receipt=read(job/"returned.json")
        assert v["detail"]==sha(job/"detail.jsonl")
        assert sha(job/"result/rollouts.jsonl")==receipt["files"]["result/rollouts.jsonl"]
        details=rows(job/"detail.jsonl")
        seq=rows(job/"result/rollouts.jsonl")
        fit=rows(job/"payload/fit.jsonl")
        used=[];checked=0
        for i,(d,z,x,b) in enumerate(zip(details,seq,fit,backup,strict=True)):
            assert d["i"]==z["i"]==b["i"]==i and d["id"]==z["id"]==x["id"]==b["id"]
            assert x["content"]==b["reply"] and d["accepted"]==z["accepted"]
            k=z["k"];gold=z["gold"];prefix=engine().decode(gold[:k])
            assert k==d["cut"] and z["tokens"][:k]==gold[:k]
            n=checked_norm(z,"ce",ARMS[key][0],k,len(gold),len(z["prompt"]))
            assert n==d["ce"]
            if not n:
                assert key=="kl"
                continue
            if d["accepted"]:
                msg=d["target"]
                assert msg==engine().decode(gold) and msg.startswith(prefix) and EOS not in gold
                source="edit"
            else:
                msg=b["reply"]
                assert k==0 and gold[-1]==EOS and msg==engine().decode(gold[:-1])
                used.append(i);source="backup"
            flags=phrases(msg,len(prefix))
            checked+=n
            forms[key].append(flags)
            forms[key+"_"+source].append(flags)
            evidence.append(dict(i=i,q=d["q"],arm=key,source=source,k=k,tokens=n,chars=len(prefix),observed=flags))
        assert checked==v["ce"] and used==meta["used"][key]
    assert len(evidence)==256 and set(forms)=={"ce","mix","backup","ce_backup","ce_edit","mix_backup","mix_edit"}
    return evidence,{a:counts(t) for a,t in forms.items()}

def reference(fits):
    jobs={k:PREV/(k+"_fit01") for k in OLD}
    refs=align_sources({**jobs,"ce":fits["ce"],"mix":fits["mix"]})
    results={}
    for key,job in jobs.items():
        xs=rows(job/"result/responses.jsonl")
        current=rows(fits[{"demo":"ce","jointdk":"mix"}[key]]/"result/responses.jsonl")
        align(xs,current)
        results[key]=dict(**counts([phrases(z["content"]) for z in xs]),
                    same=sum(x["content"]==y["content"] for x,y in zip(xs,current,strict=True)))
    return refs,results

def run(tag,local,audit,labels):
    assert all(s.isalnum() for s in (tag,local,audit))
    dest=R/tag;dest.mkdir()
    plan=get_plan();fits=fit_jobs(labels)
    assert not plan["sealed"]
    dev,groups=deployed(R/local,fits)
    refs,old=reference(fits)
    data,train=targets(fits,R/audit)
    lines(dest/"train.jsonl",data);lines(dest/"dev.jsonl",dev)
    inputs={k:sha(R/k/"verified.json") for k in [local,audit,*labels]}
    meta=dict(plan=sha(NOTE),inputs=inputs,old=old,receipts=refs,dev=groups,training=train,
              hashes={s:sha(dest/s) for s in ("train.jsonl","dev.jsonl")},steps=0,api=0)
    dump(dest/"verified.json",meta)
    print("verified",len(dev),len(data),{k:v["guided_end"] for k,v in groups["all"]["arms"].items()})

if __name__=="__main__":
    hidden()
    tag,local,audit,*labels=sys.argv[1:]
    run(tag,local,audit,labels)
