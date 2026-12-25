"""Retrospective review. Built-in warnings and card vs. reply annotations are separate from the official scores."""
import csv,sys,re
from collections import Counter,defaultdict
from statistics import mean
from .common import *
from .analysis import get_paths,profile,compare,np
from .grade import FIELDS
from .review import get
from .transfer import history
from .exposure import state
from ..history_retrieval420.live import cc
from ..history_retrieval420.evidence_card import inspect

LABELS={"可支持":"S","无依据或矛盾":"E","无依据":"E","待定":"U","无个体断言":"N","未引用":"N"}
MAP={"v4_public":"history01","a_public":"reviewA02","v4cycle02e2":"historyV42",
     "v4cycle02e3":"historyV43","v4cycle02e4":"historyV44","acycle01e2":"historyA2",
     "acycle01e3":"historyA3","mix01":"historyM"}
def annotation(tag):
    # The original V4 first-round reviewer used the 192-token export. Recheck any continuations separately.
    if tag=="v4_public":return V/"history01/annotated.jsonl"
    return R/MAP[tag]/"review.jsonl"

def roster(tag):
    return get({"v4_public":"v4","a_public":"a"}.get(tag,tag))

def run(out,tags):
    assert set(tags)<=set(MAP)
    raw_path=B/"live_harness_20261222_r1/pool01/public.jsonl"
    members={x["id"] for x in rows(dataset("V4")/"dev.jsonl")}
    raw={x["sample_id"]:cc.unpack(x) for x in rows(raw_path) if x["sample_id"] in members}
    replay=rows(R/"replay02/replay.jsonl")
    assert len(raw)==len(replay)==140
    train={}
    for arm in ["V4","retain","A","M"]:
        seen=rows(R/"exposure01"/(arm+".jsonl"))
        train[arm]=dict(n=len(seen),cards=Counter(x["candidate"] for x in seen),
             empty_question=Counter(x["q"] for x in seen if x["candidate"]=="none"),
             referenced=Counter(x["selected"] for x in seen))
    sets={};data={};tails=[];checks=[]
    for tag in tags:
        arm=profile(tag)
        scores,answers=get_paths(tag)
        group=roster(tag)
        review=annotation(tag)
        labels=rows(review)
        scored=rows(scores)
        assert len(group)==len(scored)==len(labels)==140
        cards=Counter();status=Counter();by=defaultdict(Counter);index=[];flags=[];all_rows=[]
        for i,(x,m,y,z) in enumerate(zip(group,labels,scored,replay,strict=True),1):
            assert i==x["i"]==m["i"] and x["id"]==m["id"]==y["id"]==z["id"]
            q,h=raw[y["id"]]
            assert len(h)==199 and x["history"]==m["history"]
            assert all(t in h for t in x["history"])
            answer=x["answer"]
            if tag=="v4_public":
                if m["content"]!=answer:
                    assert not m["stopped"] and answer.startswith(m["content"])
                    tails.append(dict(tag=tag,i=i,orig=m["content"],tail=answer[len(m["content"]):]))
                verdict=LABELS[m["category"]]
            else:
                assert m["answer"]==answer
                verdict=LABELS[m["verdict"]]
            card=state(x["history"])
            cards[card]+=1;status[verdict]+=1
            by[card][verdict]+=1
            if arm=="V4":
                pos=z["positions"]
                assert [h[k-1] for k in pos]==x["history"]
                check=inspect(answer,q,h,pos)
                if tag=="v4_public":assert check==z["checks"]
                flags.append(dict(i=i,status=check["status"],verdict=check["verdict"],
                                  requires_review=check["requires_review"],label=verdict))
                checks.append(dict(tag=tag,i=i,**check))
            score=y["result"]["scores"]
            if not score:assert tag in ("mix01","v4cycle02e4")
            content=mean(score[k] for k in FIELDS) if score else None
            index.append(dict(i=i,id=x["id"],q=q.splitlines()[0],card=card,label=verdict,
                              note=m["note"],content=content,history=score[FIELDS[0]] if score else None))
            if card=="none":
                all_rows.append(dict(tag=tag,i=i,q=q,n_history=len(h),history0=x["history"],answer=answer,
                                apple_in_raw=[t for t in h if "苹果" in t],label=verdict,note=m["note"]))
        data[tag]=index
        all_bad=[r for r in index if r["label"]=="E"]
        issues=[x for x in flags if x["label"]=="E"]
        sets[tag]=dict(n=140,source=sha(answers),review=sha(review),scores=sha(scores),cards=cards,
           annotation=status,by_card=dict(by),graded=sum(x["content"] is not None for x in index),
           n_high_history=sum(x["history"]>=4 for x in all_bad) if all(x["history"] is not None for x in index) else None,
           n_high_content=sum(x["content"]>=3.5 for x in all_bad) if all(x["content"] is not None for x in index) else None,
           warnings=dict(n=len(flags),review=sum(a["requires_review"] for a in flags),
                           review_bad=sum(a["requires_review"] for a in issues),
                           bad_by_status=Counter(a["status"] for a in issues),by_status=Counter(a["status"] for a in flags)))
        save(out/(tag+".empty.jsonl"),all_rows)
        save(out/(tag+".jsonl"),index)
        print(tag,status,"bad labeled history>=4",sets[tag]["n_high_history"],flush=True)
    save(out/"changed_prefixes.jsonl",tails)
    save(out/"harness_checks.jsonl",checks)
    paired={}
    for tag,a in data.items():
        if tag.endswith("_public"):continue
        base="v4_public" if profile(tag)=="V4" else "a_public"
        b=data[base]
        assert all(i["id"]==j["id"] and i["card"]==j["card"] and i["q"]==j["q"] for i,j in zip(a,b,strict=True))
        for name,issue in [("E","E"),("EU","EU")]:
            binary=lambda g:np.asarray([[float(x["label"] in issue)] for x in g])
            paired[tag+"-"+base+"_"+name]=compare(binary(a),binary(b),[i["q"] for i in a],np.ones(140,dtype=bool))
    dump(out/"verified.json",dict(source=sha(Path(__file__)),inputs=sha(raw_path),groups=sets,train=train,paired=paired,
         tails=len(tails),calls=0,review="Retrospective textual review, open-label. Not an official or blinded judgment."))
    with (out/"history.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["组别","序号","当前题","卡片正误","复核","复核说明","Content","历史评分"])
        for tag,answers in data.items():
            for x in answers:w.writerow([tag]+[x[k] for k in ["i","q","card","label","note","content","history"]])

if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2:])
