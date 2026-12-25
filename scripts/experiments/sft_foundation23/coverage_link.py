"""Join a frozen annotation of explicit expert question IDs to later model outputs without exposing references to the model."""
import csv,sys
from collections import Counter
from .common import *
from .evidence_audit import annotation,roster,LABELS
from .transfer import history

EXPERT=V/"issue_audit01/rows.jsonl"
GROUPS=["v4_public","v4cycle02e2","v4cycle02e3","v4cycle02e4","mix01"]
def run(out):
    assert sha(EXPERT)=="7ef2af356234953dd599f5617888a45d78e0942131cde7ed5184374bb6a43219"
    review=rows(EXPERT)
    by_split={}
    for split,n in [("train",420),("dev",140)]:
        a=rows(dataset("V4")/(split+".jsonl"))
        b={z["id"]:z for z in review if z["split"]==split}
        assert len(a)==len(b)==n
        rel=[]
        for i,x in enumerate(a,1):
            y=b[x['id']]
            assert y["public"]==x["public"]
            ids=[s.splitlines()[0].strip("[]") for s in history(x)]
            refs=set(y["refs"])
            missing=refs-set(ids)
            assert missing==set(y["missing"])
            item=dict(i=i,id=x["id"],q=x["public"][1]["content"].splitlines()[1],visible=ids,
                 expert=sorted(refs),missing=sorted(missing),status="未明示" if not refs else "未找齐" if missing else "已找齐",
                 polygon=y["polygon"],labels={},notes={})
            rel.append(item)
        by_split[split]=rel
    train=by_split["train"];dev=by_split["dev"]
    assert Counter(x["status"] for x in train)=={"已找齐":291,"未找齐":48,"未明示":81}
    assert Counter(x["status"] for x in dev)=={"已找齐":98,"未找齐":14,"未明示":28}
    assert sum(x["polygon"] for x in train)==26
    assert not any(x["polygon"] and x["missing"] for x in train)
    assert len(set(q["q"] for q in dev))==92
    assert not {z["q"] for z in train}&{z["q"] for z in dev}
    labels={};marks={}
    for v in GROUPS:
        answers=roster(v)
        scores=rows(annotation(v))
        for x,a,t in zip(dev,answers,scores,strict=True):
            assert x["id"]==a["id"]==t["id"]
            assert x["visible"]==[s.splitlines()[0].strip("[]") for s in a["history"]]
            assert a["history"]==t["history"]
            if v=="v4_public":
                assert a["answer"].startswith(t["content"])
                lab=LABELS[t["category"]]
            else:
                assert a["answer"]==t["answer"]
                lab=LABELS[t["verdict"]]
            x["labels"][v]=lab
            x["notes"][v]=t["note"]
        marks[v]=sha(annotation(v))
        result={}
        for s in ("全部","已找齐","未找齐","未明示"):
            pop=[x for x in dev if s=="全部" or x["status"]==s]
            tally=Counter(x["labels"][v] for x in pop)
            new=[x["i"] for x in pop if x["labels"][v]=="E" and x["labels"]["v4_public"]!="E"]
            former=[x["i"] for x in pop if x["labels"][v]!="E" and x["labels"]["v4_public"]=="E"]
            result[s]=dict(n=len(pop),count=tally,new=new,no_longer_E=former)
        labels[v]=result
        print(v,[(name,t["count"]["E"],len(t["new"]),len(t["no_longer_E"])) for name,t in result.items()],flush=True)
    save(out/"dev.jsonl",dev);save(out/"train.jsonl",train)
    with (out/"dev.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["开发行","当前题","卡中顺序","原专家题号","未找齐题号","回收情况"]+
                 [k+u for k in GROUPS for u in (" 标签"," 理由")])
        for x in dev:
            w.writerow([x["i"],x["q"],*[" ".join(x[k]) for k in ("visible","expert","missing")],x["status"]]+
                [x[j][k] for k in GROUPS for j in ("labels","notes")])
    dump(out/"verified.json",dict(calls=0,expert=sha(EXPERT),train=sha(out/"train.jsonl"),dev=sha(out/"dev.jsonl"),
          sources=marks,code=sha(Path(__file__)),n=140,train_count=420,summary=labels,
          scope="Explicit expert IDs only. Retrospective, unblinded. Same V4 prompts at 384, no conditioning or selection on scores."))
if __name__=="__main__":run(Path(sys.argv[1]))
