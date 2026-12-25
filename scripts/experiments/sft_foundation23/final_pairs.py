"""Post-hoc local paired analysis. Use every student, including ties. No new scores."""
import sys,csv
from collections import Counter
from .analysis import compare,np
from .common import *
from .grade import source

def run(out,analysis,evidence,link):
    info=read(analysis/"summary.json")
    hist=read(evidence/"verified.json")
    match=read(link/"verified.json")
    with (link/"dev.csv").open(encoding="utf-8-sig") as f: roster=list(csv.DictReader(f))
    assert len(roster)==140 and len(set(k["当前题"] for k in roster))==92
    t=[x["content"] for x in rows(dataset("V4")/"train.jsonl")]
    tags=["v4_public","v4cycle02e2","v4cycle02e3","v4cycle02e4","mix01"]
    ref=tags[0]
    current=tags[3]
    texts={};scores={};flags={};length={};summary={}
    for tag in tags:
        data=rows(source(tag))
        facts=rows(evidence/(tag+".jsonl"))
        assert len(data)==len(facts)==140 and match["sources"][tag]==hist["groups"][tag]["review"]
        assert sha(source(tag))==info["runs"][tag]["source"]==hist["groups"][tag]["source"]
        scores[tag]=np.array([[r["content"]] for r in facts],dtype=float)
        flags[tag]=np.array([[float(r["label"]=="E")] for r in facts])
        length[tag]=np.array([[len(r["tokens"])] for r in data],dtype=float)
        texts[tag]=data
        for idx,(x,y,m) in enumerate(zip(data,facts,roster,strict=True)):
            assert x["id"]==y["id"]==texts[ref][idx]["id"]
            assert x["prompt"]==texts[ref][idx]["prompt"] and x["prediction"]==texts[ref][idx]["prediction"]
            assert y["label"]==m[tag+" 标签"] and y["q"]==m["当前题"]
        new=Counter(m["回收情况"] for m in roster if m[ref+" 标签"]!="E" and m[tag+" 标签"]=="E")
        summary[tag]=dict(n=140,opening=sum(x["content"].startswith("小同学") for x in data),
           avg_tokens=float(length[tag].mean()),new_by_coverage=new,
           changed=sum(x["content"]!=y["content"] for x,y in zip(data,texts[ref],strict=True)))
        assert summary[tag]["opening"]==info["runs"][tag]["greeting"]
        if tag=="mix01":
            assert np.isfinite(scores[tag]).sum()==12
        else:
            assert abs(scores[tag].mean()-info["runs"][tag]["mean"][-1])<1e-9
    q=[r["当前题"] for r in roster]
    mask=np.ones(140,dtype=bool)
    pairs={}
    for baseline in tags[:3]:
        pair={}
        for name,x in [("Content",scores),("unsupported",flags),("answer_tokens",length)]:
            pair[name]=compare(x[current],x[baseline],q,mask)
        if baseline==ref:
            assert abs(pair["Content"]["effect"][0]-info["pairs"][current+"-"+ref]["effect"][-1])<1e-9
            assert pair["unsupported"]==hist["paired"][current+"-"+ref+"_E"]
        pairs[current+"-"+baseline]=pair
        print(baseline, pair["Content"],flush=True)
    assert len(t)==420
    dump(out/"verified.json",dict(analysis=sha(analysis/"summary.json"),history=sha(evidence/"verified.json"),
         coverage=sha(link/"dev.csv"),checks=summary,train_opening=sum(x.startswith("小同学") for x in t),
         training=len(t),pairs=pairs,hypothesis="post-hoc comparisons within the fixed development set",
         seed=42,replicates=20000,calls=0,updates=0,code=sha(Path(__file__))))
if __name__=="__main__":run(Path(sys.argv[1]),*[R/u for u in sys.argv[2:]])
