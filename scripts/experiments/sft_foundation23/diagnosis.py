"""Local-only checks of protocol, predictive labels and observed diagnosis+strategy switch."""
import sys
from .common import *
import numpy as np
from collections import Counter
import csv

def main(out):
    from ..study_cards.content_opsd import STRATEGIES
    g=gold()
    seq=rows(dataset("V4")/"dev.jsonl")
    labels=sorted(STRATEGIES)
    p={k:rows(dataset(k)/"dev.jsonl") for k in ["A","V4"]}
    q=[x["public"][1]["content"].splitlines()[1] for x in seq]
    assert len(set(q))==92
    y=[labels.index(g[x["id"]]["diagnosis"]) for x in seq]
    stats={}
    for key,t in p.items():
        m=np.zeros((4,4),dtype=int)
        for i,x in enumerate(t):
            k=x["id"]
            assert seq[i]["id"]==k
            assert x["public"][1]["content"].splitlines()[1]==q[i]
            m[y[i],labels.index(x["prediction"])]+=1
            assert x["public"][1]["content"].endswith("预测诊断："+x["prediction"]+"\n教学策略："+STRATEGIES[x["prediction"]]+"\n请直接写教学反馈。")
            assert g[k]["strategy"]==STRATEGIES[g[k]["diagnosis"]]
        n=m.sum(axis=1)
        hits=m.diagonal()
        stats[key]=dict(matrix=m.tolist(),n=int(n.sum()),correct=int(hits.sum()),recall=(hits/n).tolist(),support=n.tolist(),
                        macro_f1=float((2*hits/(n+m.sum(axis=0))).mean()))
    assert stats["V4"]["matrix"]==read(R/"replay01/verified.json")["matrix"]
    pairs=[]
    for i,x in enumerate(seq):
        k=x["id"]
        old=p["A"][i]["prediction"];new=x["prediction"];gt=g[k]["diagnosis"]
        pairs.append([i+1,k,q[i],old,new,gt,int(new==gt)-int(old==gt),old!=new])
    with (out/"switch.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["序号","样本","题目","旧预测","新版预测","金标","新版正确数变化","预测改变"]);w.writerows(pairs)
    delta=[x[6] for x in pairs]
    report=dict(classes=labels,models=stats,better=delta.count(1),worse=delta.count(-1),changed=sum(x[-1] for x in pairs),
                tied=delta.count(0),n=140,source=sha(Path(__file__)),api=0)
    print(report)
    dump(out/"verified.json",report)
if __name__=="__main__":
    main(Path(sys.argv[1]))
