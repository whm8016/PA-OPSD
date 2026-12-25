"""Local association between blinded step-level math readings and official Content."""
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean
import re
import sys

from . import R, SRC, DEV, dump, lines, rows, sha, hidden, read
from .dashboard import math_labels
from .report import LABELS, NAMES, fmt, interval
from .grade import ARMS
from ..dk_teacher128 import qid, header
from ..dk_teacher128.compare import bootstrap
from ..tutor_readout20.audit import bind_hash
from ..tutor_readout20.review import use

PLAN=R/"评分与验算约定.md"


def dedup(item,known):
    unique={}
    for model,ans in item["responses"].items():
        key=bind_hash(item["question"],ans["text"])
        label=known[key]
        values={"mean4":ans["mean4"],**ans["scores"]} if ans["scores"] is not None else None
        if values is not None:
            assert set(values)==set(NAMES)
            assert values["mean4"]==mean(values[k] for k in NAMES[1:5])
        if key not in unique:
            unique[key]=dict(key=key,arms=[],scores=values,text=ans["text"],**label)
        e=unique[key]
        assert e["scores"]==values and e["text"]==ans["text"]
        e["arms"].append(model)
    return list(unique.values())


def stats(records):
    all_text=[a for x in records for a in x["unique"]]
    valid=[a for a in all_text if a["scores"] is not None]
    freq=Counter(x["main"] for x in all_text)
    n=Counter(x["main"] for x in valid)
    eligible=[]
    before=0
    for x in records:
        a=x["unique"]
        before+=int({"E","P"}<={t["main"] for t in a})
        groups={k:[t["scores"] for t in a if t["scores"] is not None and t["main"]==k] for k in ("P","E")}
        if not all(groups.values()):
            continue
        sizes={k:len(v) for k,v in groups.items()}
        row={}
        for k in NAMES:
            p,e=([s[k] for s in groups[c]] for c in ("P","E"))
            d=[u-v for u,v in product(p,e)]
            row[k]=dict(P=mean(p),E=mean(e),d=mean(p)-mean(e),
                        win=mean(v>0 for v in d),lose=mean(v<0 for v in d),tie=mean(v==0 for v in d))
        eligible.append(dict(i=x["i"],qid=x["qid"],counts=sizes,values=row))
    ids=[p["qid"] for p in eligible]
    compare={}
    if eligible:
        for k in NAMES:
            tmp=[x["values"][k] for x in eligible]
            v={u:mean(s[u] for s in tmp) for u in ("P","E","d","win","lose","tie")}
            assert abs(v["win"]+v["tie"]+v["lose"]-1)<1e-9
            v["ci"]=bootstrap([s["d"] for s in tmp],ids)
            compare[k]=v
    return dict(n=len(records),distinct=len(all_text),valid=len(valid),ratings=dict(freq),valid_by_class=dict(n),
                missing=len(all_text)-len(valid),mixed_blind=before,mixed=len(eligible),clusters=len(set(ids)),
                error_high=sum(x["main"]=="E" and x["scores"]["mean4"]>=4 for x in valid),
                pair=compare),eligible


def report(r):
    output=["# 同一名学生的不同稿，数学验算与教学打分是否同向","",
            f"{r['n']} 人的纯文字题，每人五稿。按人及全文去重后 {r['distinct']} 稿，得分有效 {r['valid']} 稿，缺失 {r['missing']} 稿。"
            f"第一位 AI 审阅者判为有明确数学错误的稿中，{r['valid_by_class'].get('E',0)} 稿有分，{r['error_high']} 稿四维均分达到 4 分。","",
            f"{r['mixed_blind']} 人同时有明确错误稿与可推进稿，其中 {r['mixed']} 人两类均有可比分数，分属 {r['clusters']} 道当前题。"
            "先在每人每类中平均，再按人等权。正差表示可推进稿的得分更高。胜平负先算该生所有跨类组合的比例，再对学生平均。","",
            "|项目|可推进|明确错误|差值|题号聚类 95% 区间|可推进胜 / 平 / 负|","|---|---:|---:|---:|---:|---:|"]
    if r["pair"]:
        for k,name in zip(NAMES,LABELS,strict=True):
            v=r["pair"][k]
            cnt=" / ".join(f"{v[h]*100:.1f}%" for h in ("win","tie","lose"))
            output.append("|"+"|".join([name,fmt(v["P"]),fmt(v["E"]),fmt(v["d"]),interval(v["ci"]),cnt])+"|")
    output+=["","本表只描述关联。稿件同时在表达、策略、长度和历史证据等方面不同。单一教学评分不能代替数学验算。"
             "完整代答与不足以判定的回答保留在原始分母。开发集反复使用，没有加入图题、封存集或额外评分。"
             "按题号聚类重抽 20,000 次，种子 42。逐稿证据见 records.jsonl，逐人差见 paired.jsonl。",""]
    return "\n".join(output)


def main():
    hidden()
    tag,source,*labels=sys.argv[1:]
    assert re.fullmatch("[a-z0-9_]+",tag) and re.fullmatch("[a-z0-9_]+",source)
    p=R/tag
    p.mkdir()
    raw=R/source
    assert all(sha(raw/n)==h for n,h in read(raw/"verified.json")["sha"].items())
    known=math_labels(labels)
    data=[]
    for item,d in zip(rows(raw/"responses.jsonl"),rows(DEV),strict=True):
        assert item["id"]==d["id"] and item["question"]==qid(d)
        assert tuple(item["responses"])==ARMS
        if item["image"]:
            continue
        data.append(dict(i=item["order"],qid=item["question"],prompt=header(d),unique=dedup(item,known)))
    assert len(data)==86
    summary,eligible=stats(data)
    lines(p/"records.jsonl",data)
    lines(p/"paired.jsonl",eligible)
    dump(p/"summary.json",summary)
    (p/"验算与评分.md").write_text(report(summary),"utf8")
    dump(p/"verified.json",dict(api=0,steps=0,n=len(data),source=sha(raw/"verified.json"),plan=sha(PLAN),
         labels={t:sha(use(t,"labels.jsonl")) for t in labels},code=sha(SRC/"cross_read.py"),
         files={f.name:sha(f) for f in p.iterdir()}))
    print(report(summary))


if __name__=="__main__":
    main()
