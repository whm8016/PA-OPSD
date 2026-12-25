"""Inspect reference losses, without rewriting references or affecting training / evaluation."""
from collections import Counter, defaultdict
from statistics import mean
import csv
import re
import sys
from .common import *

REFERENCE=re.compile(r"[\[【]\s*\d{1,6}(?:\s*[,，、]\s*\d{1,6})*\s*[\]】]|(?:第|题号)\s*\d+\s*题|刚才")
CATS=["citation_or_recent","early","digit","other","end"]

def groups(text,target,tok):
    e=tok.encode(text,add_special_tokens=False)
    assert e.ids+[151645]==target
    spans=[i.span() for i in REFERENCE.finditer(text)]
    labels=[]
    for j,(lo,hi) in enumerate(e.offsets):
        if any(x<hi and y>lo for x,y in spans):
            labels.append("citation_or_recent")
        elif j<8:
            labels.append("early")
        elif re.search(r"[0-9]",text[lo:hi]):
            labels.append("digit")
        else:
            labels.append("other")
    return labels+["end"]

def describe(x):
    cur, tail=x["public"][1]["content"].split("学情记录\n")
    cards=json.loads(tail.splitlines()[0])["可引用历史"]
    assert all(y.endswith(("正确","错误")) for y in cards)
    q=cur.splitlines()[1]
    return dict(q=q,hist=[r.splitlines()[0] for r in cards],image="question_" in cur,
                right=sum(y.endswith("正确") for y in cards),wrong=sum(y.endswith("错误") for y in cards))

def calculate(folder, variant, stages):
    packed=dataset(variant)
    f=packed/"check.jsonl"
    assert sha(f)==read(packed.parent/"verified.json")[variant]["hashes"]["check.jsonl"]
    check=rows(f)
    tok=engine()
    metadata=[describe(t) for t in check]
    tr=[z for z,x in zip(metadata,check) if x["split"]=="train"]
    dv=[z for z,x in zip(metadata,check) if x["split"]=="dev"]
    train_ids={r["q"] for r in tr}
    dev_ids={r["q"] for r in dv}
    assert len(dev_ids)==92 and not train_ids&dev_ids
    records=[groups(t["content"],t["target"],tok) for t in check]
    summary={}
    for split in ["train","dev"]:
        sub=[(t,m) for t,m in zip(check,metadata) if t["split"]==split]
        top=Counter(m["q"] for t,m in sub).most_common(6)
        summary[split]=dict(n=len(sub),unique=len(set(m["q"] for t,m in sub)),top6=top,
            with_image_marker=sum(m["image"] for t,m in sub),recent_word=sum("刚才" in t["content"] for t,m in sub),
            starts=sum(t["content"].startswith("小同学") for t,m in sub),
            references=sum(bool(re.search(r"\[\d+\]",t["content"])) for t,m in sub),
            history_present=sum(bool(m["hist"]) for t,m in sub),
            right=sum(m["right"] for t,m in sub),wrong=sum(m["wrong"] for t,m in sub),
            other_split_current_in_card=len(set(k for t,m in sub for k in m["hist"]) & (dev_ids if split=="train" else train_ids)),
            snapshots={})
    for tag in stages:
        metric=read(R/tag/"verified.json")
        suf="_initial_gpu" if tag=="mix01_initial" else "_full_gpu" if tag in ("v4val01","aval01") else "_val_gpu"
        path=R/metric.get("loss_folder",tag.removesuffix("_initial")+suf)/"result/loss.jsonl"
        assert sha(path)==metric["source"] and metric["frozen"] and metric["receipt"]["updates"]==0
        vals=rows(path)
        people=[]
        for t,r,g,m in zip(check,vals,records,metadata,strict=True):
            assert t["id"]==r["id"] and t["split"]==r["split"]
            samples=defaultdict(list)
            for c,ce in zip(g,r["position_ce"],strict=True):
                samples[c].append(ce)
            frac={c:sum(samples[c])/len(g) for c in CATS}
            assert abs(sum(frac.values())-r["loss"])<2e-5
            core=samples["digit"]+samples["other"]
            assert core
            people.append(dict(id=r["id"],split=r["split"],q=m["q"],image=m["image"],ce=r["loss"],
                    core=mean(core),end=r["eos_ce"],end_top1=r["top_eos"] in EOS,
                    count=dict(Counter(g)),loss_contribution=frac))
        save(folder/(tag+".jsonl"),people)
        for split in ["train","dev"]:
            sel=[z for z in people if z["split"]==split]
            by_question=defaultdict(list)
            for z in sel:by_question[z["q"]].append(z["ce"])
            per_q=mean(mean(k) for k in by_question.values())
            contrib={c:mean(z["loss_contribution"][c] for z in sel) for c in CATS}
            assert abs(sum(contrib.values())-metric[split]["loss"])<1e-5
            stats=summary[split]["snapshots"][tag]=dict(
                ce=metric[split]["loss"],core_ce=mean(z["core"] for z in sel),mean_question_ce=per_q,
                eos_ce=metric[split]["eos"],eos_top1=metric[split]["eos_top1"],contribution=contrib,
                token_counts={c:sum(z["count"].get(c,0) for z in sel) for c in CATS},
                n=len(sel),tokens=metric[split]["tokens"])
            assert sum(stats["token_counts"].values())==stats["tokens"]
            print(tag,split,"total / without first 8, EOS, bracketed numbers and '刚才' / question-weighted",
                  *(round(stats[k],4) for k in ("ce","core_ce","mean_question_ce")),flush=True)
    return summary

def main(out,extra):
    branches={"V4":["v4val01"]+[t for t in extra if t.startswith("v4")],"A":["aval01"]+[t for t in extra if t.startswith("a")]}
    if "mix01" in extra:branches["M"]=["mix01_initial","mix01"]
    result={k:calculate(out,k,v) for k,v in branches.items()}
    dump(out/"verified.json",dict(branches=branches,results=result,script=sha(Path(__file__)),api=0))
    with (out/"decomposition.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["路线","权重","数据","人数","CE","剔除开头编号时间和结束符后CE","同题等权CE","结束符CE","结束符预测第1",*CATS])
        for arm,g in result.items():
            for split,v in g.items():
                for tag,t in v["snapshots"].items():
                    w.writerow([arm,tag,split,t["n"],t["ce"],t["core_ce"],t["mean_question_ce"],t["eos_ce"],t["eos_top1"],
                                *[t["contribution"][c] for c in CATS]])

if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:])
