"""Sensitivity to repeated problems and overlap with the earlier training cards."""
from collections import defaultdict,Counter
from statistics import mean
import csv,sys
from .analysis import compare,profile,np
from .common import *

def paired(tag,base,arms,meta):
    a,b=arms[tag],arms[base]
    assert len(a)==len(b)==len(meta)==140
    for row,other,link in zip(a,b,meta,strict=True):
        assert row["键"]==other["键"]==link["id"]
        assert row["当前题"]==other["当前题"]==link["q"]
    questions=[x["当前题"] for x in a]
    repeats=Counter(questions)
    assert len(repeats)==92
    v=np.asarray([[float(x["四维平均"])] for x in a])
    u=np.asarray([[float(x["四维平均"])] for x in b])
    masks={"all":[True]*len(meta),"one_student_per_problem":[repeats[t]==1 for t in questions],
        "repeated":[repeats[t]>1 for t in questions],"old_evidence":[t["role"]=="evidence" for t in meta],
        "card_only":[t["role"]=="card_only" for t in meta],"not_in_training_cards":[t["role"]=="absent" for t in meta],
        "contains_image_marker":[t["image"] for t in meta],"no_image_marker":[not t["image"] for t in meta],
        "procedural_prediction_correct":[t["实际输入诊断"]==t["官方诊断"] and t["实际输入诊断"]=="Procedural Error" for t in b],
        "diagnosis_correct_initially":[t["实际输入诊断"]==t["官方诊断"] for t in b],
        "diagnosis_wrong_initially":[t["实际输入诊断"]!=t["官方诊断"] for t in b]}
    tables={}
    for k,l in masks.items():
        mask=np.asarray(l,dtype=bool)
        if mask.any():
            c=compare(v,u,questions,mask)
            tables[k]=dict(left=tag,right=base,mean=float(v[mask].mean()),baseline=float(u[mask].mean()),**c)
    assert sum(tables[x]["n"] for x in ["old_evidence","card_only","not_in_training_cards"])==140
    delta=(v-u).ravel()
    groups=defaultdict(list)
    for q,d in zip(questions,delta):groups[q].append(float(d))
    avg=[mean(x) for x in groups.values()]
    total=sum(delta)
    omitted=[(float(total)-sum(group))/(140-len(group)) for group in groups.values()]
    ix=int(np.argmax([abs(sum(g)) for g in groups.values()]))
    top=list(groups)[ix]
    report=dict(tag=tag,control=base,groups=tables,k=92,per_problem=mean(avg),
            clusters_up=sum(x>0 for x in avg),clusters_down=sum(x<0 for x in avg),
            clusters_tied=sum(x==0 for x in avg),largest_contribution=top,largest_total=sum(groups[top]),
            leave_one_range=[min(omitted),max(omitted)],changed=sum(m["首答"]!=n["首答"] for m,n in zip(a,b)))
    print(tag,base,"student",round(float(np.mean(delta)),4),"problem",round(report["per_problem"],4),
          "absent",round(tables["not_in_training_cards"]["effect"][0],4),"leave-one",[round(t,4) for t in report["leave_one_range"]])
    return report

def main(out,src):
    report=read(src/"summary.json")
    arms=defaultdict(list)
    with (src/"answers.csv").open(encoding="utf-8-sig",newline="") as f:
        for d in csv.DictReader(f):arms[d["组别"]].append(d)
    assert set(arms)==set(report["runs"])
    controls={"A":"a_public","V4":"v4_public","M":"v4_public"}
    values={}
    for tag in arms:
        if tag.endswith(("_public","_old")) or report["runs"][tag]["graded"]<140:continue
        arm="M" if tag.startswith("mix") else profile(tag)
        exposure=rows(R/"exposure01"/(arm+"_dev.jsonl"))
        base=controls[arm]
        key=tag+"-"+base
        c=values[key]=paired(tag,base,arms,exposure)
        assert abs(c["groups"]["all"]["effect"][0]-report["pairs"][key]["effect"][-1])<1e-8
        if tag.endswith(("e3","e4")):
            last=tag[:-1]+str(int(tag[-1])-1)
            if last in arms:values[tag+"-"+last]=paired(tag,last,arms,exposure)
    dump(out/"verified.json",dict(source=sha(src/"answers.csv"),analysis=sha(src/"summary.json"),code=sha(Path(__file__)),
            exposure=sha(R/"exposure01/verified.json"),pairs=values,api=0))
    with (out/"strata.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["本组","基准","分组","人数","题数","本组均分","基准均分","差值","区间下界","区间上界","升","平","降"])
        for t in values.values():
            for group,z in t["groups"].items():
                w.writerow([z["left"],z["right"],group,z["n"],z["clusters"],z["mean"],z["baseline"],
                            z["effect"][0],*z["ci"],z["wins"],z["ties"],z["losses"]])
if __name__=="__main__":main(Path(sys.argv[1]),R/sys.argv[2])
