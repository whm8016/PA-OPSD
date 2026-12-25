"""Compare the same people, same questions and same step indices. No new generation or re-scoring."""
import sys,csv
from collections import Counter,defaultdict
from statistics import mean
import numpy as np
from .common import *
from .analysis import compare
from .curves import trace

def matched(arm,tag,base,index,roster,losses,subjects,parent_steps):
    steps=trace(arm,[]) if tag.endswith("_public") else [x["loss"] for x in rows(R/(tag+"_formal/result/steps.jsonl"))]
    n=105 if arm=="V4" else 32
    assert len(steps)==n
    a=roster[tag];b=roster[base]
    v=losses[index];u=losses[{ "A":"aval01","M":"mix01_initial","V4":"v4val01"}[arm]]
    assert len(a)==len(b)==len(v)==len(u)==140
    people=[]
    for k,(l,r,d,e) in enumerate(zip(a,b,v,u,strict=True),1):
        assert l["id"]==r["id"]==d["id"]==e["id"]
        assert l["q"]==r["q"]==d["q"]==e["q"]
        people.append(dict(tag=tag,baseline=base,i=k,q=l["q"],id=l["id"],delta=l["content"]-r["content"],
            score=l["content"],ce=d["ce"],d_ce=d["ce"]-e["ce"],d_core=d["core"]-e["core"],
            new_issue=l["label"]=="E" and r["label"]!="E",resolved=l["label"]!="E" and r["label"]=="E"))
    by=defaultdict(list)
    for t in people:by[t["q"]].append(t)
    assert len(by)==92
    aggregate=[]
    for q,vals in by.items():
        aggregate.append(dict(group=tag,q=q,n=len(vals),score=mean(x["score"] for x in vals),delta=mean(x["delta"] for x in vals),
               ce=mean(x["ce"] for x in vals),d_ce=mean(x["d_ce"] for x in vals),total=sum(x["delta"] for x in vals),
               new=sum(x["new_issue"] for x in vals),resolved=sum(x["resolved"] for x in vals)))
    grouped=[x["delta"] for x in aggregate]
    ci=np.quantile(np.random.default_rng(42).choice(grouped,size=(20000,len(grouped))).mean(axis=1),[.025,.975])
    main=max(aggregate,key=lambda x:abs(x["total"]))
    remaining=[x for x in people if x["q"]!=main["q"]]
    grade=lambda xs:dict(n=len(xs),content=mean(i["delta"] for i in xs) if xs else None,
        win=sum(i["delta"]>0 for i in xs),loss=sum(i["delta"]<0 for i in xs),tie=sum(i["delta"]==0 for i in xs))
    total=sum(x["delta"] for x in people)
    stats=dict(tag=tag,base=base,steps=n,online=mean(steps),first8=mean(steps[:8]),last8=mean(steps[-8:]),
         same_step_lower=sum(x<y for x,y in zip(steps,parent_steps,strict=True)) if parent_steps else None,
         paired_people=grade(people),net_points=total,worst_case_removal=grade(remaining) if tag!=base else None,
         top=main if tag!=base else None,avg_question=mean(x["score"] for x in aggregate),
         question_delta=mean(grouped),question_ci=ci.tolist(),question_stats=grade(aggregate),
         dev_ce_lower=grade([x for x in people if x["d_ce"]<0]),dev_ce_higher=grade([x for x in people if x["d_ce"]>0]),
         pearson=None if tag==base or len(set(x["delta"] for x in people))==1 else
             float(np.corrcoef([x["d_ce"] for x in people],[x["delta"] for x in people])[0,1]))
    assert abs(mean(t["score"] for t in people)-subjects[tag]["mean"][-1])<1e-10
    print(tag,"equal problem weight",round(stats["avg_question"],4),"net",total,"max abs contributor",stats["top"],flush=True)
    return stats,people,aggregate,steps

def main(out,analysis,loss,hist):
    s=read(analysis/"summary.json")
    src=read(loss/"verified.json")
    evidence=read(hist/"verified.json")
    roster={};z={}
    for tag,rec in evidence["groups"].items():
        assert rec["scores"]==s["runs"][tag]["scores"]
        roster[tag]=rows(hist/(tag+".jsonl"))
    for t in src["branches"].values():
        for tag in t:
            z[tag]=[x for x in rows(loss/(tag+".jsonl")) if x["split"]=="dev"]
    agg={};people=[];questions=[]
    for arm,tags in src["branches"].items():
        base="a_public" if arm=="A" else "v4_public"
        parent=None
        for j,t in enumerate(tags):
            if t=="mix01_initial":continue
            tag=t if j else base
            if s["runs"][tag]["graded"]!=140:
                assert s["runs"][tag]["mean"]==[None]*6
                continue
            rep,p,g,parent=matched(arm,tag,base,t,roster,z,s["runs"],parent)
            agg[tag]=rep
            people+=p;questions+=g
    save(out/"people.jsonl",people)
    save(out/"questions.jsonl",questions)
    with (out/"questions.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["组别","题号","人数","组内均分","相对首轮均分差","本题对总净分贡献","开发CE","相对首轮CE差","新增无依据或矛盾","原问题未再标E"])
        for x in questions:w.writerow([x[k] for k in ["group","q","n","score","delta","total","ce","d_ce","new","resolved"]])
    dump(out/"verified.json",dict(summary=agg,source=sha(Path(__file__)),analysis=sha(analysis/"summary.json"),
         losses=sha(loss/"verified.json"),review=sha(hist/"verified.json"),people=sha(out/"people.jsonl"),
         problems=sha(out/"questions.jsonl"),calls=0))
if __name__=="__main__":
    main(Path(sys.argv[1]),*[R/t for t in sys.argv[2:5]])
