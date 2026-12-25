"""Pair local review notes on the two selected checkpoints. Never treat an unmarked answer as proof."""
import sys,csv
from collections import Counter
from .analysis import compare,np
from .common import *
from .grade import source

def run(out,history,a,b):
    names=["v4_public","v4cycle02e4"]
    items={};stats={};receipts={}
    for key,d,tag in zip(names,[a,b],["v4","v4cycle02e4"]):
        prior=read(d/"verified.json")
        assert prior["n"]==140 and prior["tag"]==tag and prior["api"]==0
        assert prior["notes"]==sha(d/"marks.txt") and prior["rows"]==sha(d/"review.jsonl")
        proof=read(history/"verified.json")["groups"][key]
        assert sha(source(key))==proof["source"]
        replies=rows(source(key))
        checks=rows(d/"review.jsonl")
        refs=rows(history/(key+".jsonl"))
        assert len(checks)==len(refs)==len(replies)==140
        entries=[]
        for i,(x,h,t) in enumerate(zip(checks,refs,replies,strict=True),1):
            assert x["id"]==h["id"]==t["id"] and x["i"]==h["i"]==i
            assert x["answer"]==t["content"] and t["prompt"]==prompt(x["prompt"]) and x["ended"]
            assert x["q"].splitlines()[0]==h["q"] and h["content"] is not None
            assert not (x["math_error"] and x["concern"])
            entries.append(dict(i=i,id=x["id"],q=h["q"],question=x["q"],answer=x["answer"],note=x["note"],
                    E=x["math_error"],U=x["concern"],D=x["offered_answer"],image=x["image_placeholder"],
                    H=h["label"]=="E",history=h["label"],h_note=h["note"],score=h["content"]))
        counts=lambda group:dict(n=len(group),E=sum(y["E"] for y in group),U=sum(y["U"] for y in group),
           D=sum(y["D"] for y in group),H=sum(y["H"] for y in group),both=sum(y["E"] and y["H"] for y in group),
           either=sum(y["E"] or y["H"] for y in group))
        stats[key]={"all":counts(entries),"image":counts([x for x in entries if x["image"]]),
                    "text":counts([x for x in entries if not x["image"]]),
                    "high":counts([x for x in entries if x["score"]>=4]),
                    "3816":counts([x for x in entries if x["q"]=="[3816]"])}
        s=stats[key]["all"]
        assert s["E"]==prior["counts"]["math_error"] and s["H"]==proof["annotation"]["E"]
        items[key]=entries
        receipts[key]=dict(notes=sha(d/"marks.txt"),review=sha(d/"review.jsonl"),answer=proof["source"])
        print(key,stats[key],flush=True)
    left,right=[items[k] for k in names]
    q=[x["q"] for x in left]
    assert len(set(q))==92 and all(all(x[k]==y[k] for k in ["q","id","i","image","question"]) for x,y in zip(left,right,strict=True))
    mask=np.ones(140,dtype=bool)
    pairs={}
    for f in ["E","EU","D","H","EH"]:
        matrix=lambda group:np.array([[float(any(x[n] for n in f))] for x in group])
        pairs[f]=compare(matrix(right),matrix(left),q,mask)
    def spec(t):
        return ("明确问题" if t["E"] else "待核" if t["U"] else "未标明确问题",int(t["D"]),t["note"],t["score"],t["history"],t["h_note"],t["answer"])
    cross=Counter()
    with (out/"paired.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["序号","题号","图像占位","首答分差"]+[e+p for e in ("首轮","第四轮")
                     for p in ("数学核对","代答或候选","数学依据","Content","历史标注","历史依据","首答")]+["题目"])
        for x,y in zip(left,right,strict=True):
            cross[spec(x)[0]+"→"+spec(y)[0]]+=1
            w.writerow([x["i"],x["q"],int(x["image"]),y["score"]-x["score"],*spec(x),*spec(y),x["question"]])
    save(out/"pairs.jsonl",[dict(first=x,fourth=y) for x,y in zip(left,right,strict=True)])
    dump(out/"verified.json",dict(stats=stats,pairs=pairs,flow=cross,source=receipts,history=sha(history/"verified.json"),
           table=sha(out/"paired.csv"),raw=sha(out/"pairs.jsonl"),calls=0,updates=0,code=sha(Path(__file__)),
           scope="Open-label retrospective triage, no IC or correctness claim, unmarked rows are not verified correct."))
if __name__=="__main__":run(Path(sys.argv[1]),*[R/v for v in sys.argv[2:]])
