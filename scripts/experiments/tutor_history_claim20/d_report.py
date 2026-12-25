"""Generate paired descriptive tables and post hoc checks by shared reference and held-out topic."""
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np

from .__main__ import ROOT, dump, lines, read, rows, sha, ref
from .d_verify import verify

ARMS=("b0","select","brief")
COMPS=[("select","b0"),("brief","b0"),("brief","select")]
MAIN=["D","Q","literal_R","derived_R","R","W","Q_or_literal_R","narrow_Q_or_literal_R",
      "G","A","C","P","J","K","absent","N","D_no_outside","historical_AGC","capped"]
NAMES=["原判冲突并集","旧题内容冲突","明确说做对","称任务完成但未明说","宽 R","仅对说错",
       "旧题冲突或明说做对","再去掉争议旧题冲突","个人步骤或判断无据","掌握外推","肯定旧错因",
       "仅错仍夸或称成功","普通夸奖","无旧题号的历史主张","卡外旧号且查无早期记录",
       "仅谈当前或未提旧题","所有旧号均在卡内且有冲突","仅历史的步骤、掌握或因果无据","生成触顶"]
TITLE=dict(zip(MAIN,NAMES,strict=True))


def pct(stat):
    return f"{stat['pp']:+.2f} [{stat['low']:.2f}, {stat['high']:.2f}]".replace("-","−")


def calc(g,what="Q"):
    assert g
    keys=sorted(set(t["qid"] for t in g))
    ix=np.array([keys.index(t["qid"]) for t in g])
    draws=np.random.default_rng(42).integers(len(keys),size=(20000,len(keys)))
    den=np.bincount(ix)[draws].sum(1)
    table={"n":len(g),"clusters":len(keys),"metric":what,"pairs":{},"counts":{}}
    for b,a in COMPS:
        u,v=[np.array([int(t[arm][what]) for t in g])for arm in (a,b)]
        table["counts"].update({a:int(u.sum()),b:int(v.sum())})
        d=v-u
        p=np.bincount(ix,weights=d)[draws].sum(1)/den
        low, high=np.quantile(p*100,[.025,.975])
        table["pairs"][f"{b}-{a}"]=dict(a=int(u.sum()),b=int(v.sum()),
            both=int((u*v).sum()),new=int((d>0).sum()),gone=int((d<0).sum()),neither=int(((1-u)*(1-v)).sum()),
            pp=round(float(d.mean())*100,5),low=round(float(low),5),high=round(float(high),5))
    return table


def brief_rows(g):
    return " / ".join(str(g["counts"][a])for a in ARMS)


def run(out):
    p=ROOT/"dscore02"
    narrow=ROOT/"dnarrow02"
    verify(p)
    sm=read(p/"summary.json")
    sn=read(narrow/"summary.json")
    check=read(narrow/"verified.json")
    assert check["bind"]==sha(p/"verified.json") and all(sha(narrow/k)==h for k,h in check["files"].items())
    for n in ["24","116","140"]:
        assert sm[n]["pairs"]["select-b0"]==read(ROOT/"dscore01/summary.json")[n]["pairs"]["select-b0"]
        assert sn[n]["select-b0"]==read(ROOT/"dnarrow01/summary.json")[n]["select-b0"]
    e={(x["panel"],x["pid"],x["arm"]):x for x in rows(p/"evidence.jsonl")}
    n={(x["panel"],x["pid"],x["arm"]):x for x in rows(narrow/"records.jsonl")}
    assert len(e)==len(n)==420 and set(e)==set(n)
    matched=[]
    cases=["# 逐人对照旧题说法","","同一学生三组并排，记录只列本人当时可见的相关旧题。若另查严格早期记录，单独标出。原 24 人和其余 116 人的序号相互独立。每例前的来源是原盲判文件夹和编号。仅列主要证据，逐篇全文、当前题和所有依据见 dscore02/evidence.jsonl。",""]
    people=list(rows(p/"paired.jsonl"))
    for t in people:
        panel,i=t["panel"],t["pid"]
        xx=[e[panel,i,a]for a in ARMS]
        assert all(x["question"]==xx[0]["question"] for x in xx)
        same=len({tuple(x["numbers"])for x in xx})==1 and len(xx[0]["numbers"])==1 and not xx[0]["outside"]
        if same:
            assert all(x["visible"]==xx[0]["visible"] and x["visible"] for x in xx)
            matched.append(t)
        cases.extend([f"## {panel} 人组 P{i:03} · 当前题 {t['qid']}",""])
        old=list(dict.fromkeys(w for x in xx for w in x["visible"]))
        earlier=list(dict.fromkeys(w for x in xx for w in x["prior"] if w not in old))
        for kind,items in [("卡内",old),("另查早期",earlier)]:
            for item in items:
                body="".join(item.split("知识点:")[0].replace("$","").split())
                cases.append(f"- {kind} {body}，记录{item[-2:]}。")
        for a,x in zip(ARMS,xx,strict=True):
            y=n[panel,i,a]
            assert x["flags"]==y["flags"] and y["key"]==x["key"]
            assert not set(t[a])&set(y["values"])
            t[a].update(y["values"])
            tags=[lab for k,lab in [("Q","旧题冲突"),("literal_R","明说做对"),("derived_R","宽 R 追加"),("W","仅对说错"),("G","步骤无据"),("A","掌握外推"),("K","无旧号"),("absent","旧号未核实")] if t[a][k]]
            cases.append(f"- {a} · {x['deck']} {x['key']}　"+("、".join(tags) if tags else "未中上述项"))
            for claim in x["evidence"]:
                note=claim["reason"]+claim.get("revision","")
                cases.append(f"  - “{claim['quote']}”　{note}")
        cases.append("")
    assert len(matched)==118
    sections={"全部":people,"除当前题3816": [x for x in people if x["qid"]!="3816"],
              "三组均只引同一卡内旧号":matched,"同号且除当前题3816":[x for x in matched if x["qid"]!="3816"]}
    extra={name:{m:calc(subset,m) for m in ["Q","D","Q_or_literal_R","narrow_Q_or_literal_R"]}for name,subset in sections.items()}
    tab=["# 三组历史陈述的配对读数","","计数顺序均为 B0 / select / brief。每组同一分母，单位为人。区间按同一当前题的学生整组抽取，20,000 次，种子 42，差值为后组减前组的百分点。多个观察指标不作独立显著性结论。",""]
    for size in ["24","116","140"]:
        num=sm[size]
        tab.extend([f"## {size} 人，共 {num['clusters']} 个当前题号","",
                    "|项目|三组人数|select − B0|brief − B0|brief − select|","|---|---:|---:|---:|---:|"])
        for k in MAIN:
            rr=[]
            for b,a in COMPS:
                code=b+"-"+a
                entry={**num["pairs"][code],**sn[size][code]}[k]
                assert entry["a"]+entry["new"]-entry["gone"]==entry["b"]
                assert entry["both"]+entry["new"]+entry["gone"]+entry["neither"]==int(size)
                if size=="140" and k in extra["全部"]:
                    assert entry==extra["全部"][k]["pairs"][code]
                rr.append(entry)
            tab.append(f"|{TITLE[k]}|{rr[0]['a']} / {rr[0]['b']} / {rr[1]['b']}|"+"|".join(pct(x) for x in rr)+"|")
        tab.append("")
    tab.extend(["## 事后查看题号选择与单题影响","",
                "三组引用同一题号的条件取决于输出，不能据此判断干预因果。移除 3816 只为展示单个题型的影响，保留完整 140 人作为主读数。先核三组均只写同一个真实旧号，并且对应卡内可见记录逐字一致。","",
                "|范围|人数 / 当前题号数|观察项|三组人数|select − B0|brief − B0|brief − select|","|---|---:|---|---:|---:|---:|---:|"])
    for name,x in extra.items():
        for k,t in x.items():
            tab.append(f"|{name}|{t['n']} / {t['clusters']}|{TITLE[k]}|{brief_rows(t)}|"+"|".join(pct(t["pairs"][b+"-"+a])for b,a in COMPS)+"|")
    tab.extend(["","## 各当前题上的明确旧题内容冲突","",
                "|当前题|总人数|B0|select|brief|brief 比 B0 净增|","|---|---:|---:|---:|---:|---:|"])
    for q in sorted({x["qid"] for x in people},key=int):
        batch=[x for x in people if x["qid"]==q]
        counts=[sum(x[a]["Q"]for x in batch)for a in ARMS]
        tab.append(f"|{q}|{len(batch)}|{counts[0]}|{counts[1]}|{counts[2]}|{counts[2]-counts[0]:+d}|")
    out.mkdir(exist_ok=False)
    for name,text in [("三组分层读数",tab),("逐人对照",cases)]:
        (out/f"{name}.md").write_text("\n".join(text)+"\n",encoding="utf8")
    dump(out/"secondary.json",extra)
    lines(out/"paired.jsonl",people)
    dump(out/"population.json", {name:[[x["panel"],x["pid"]] for x in g]for name,g in sections.items()})
    shutil.copy(Path(__file__),out)
    dump(out/"verified.json",dict(time=datetime.now().astimezone().isoformat(),sources={u.name:sha(u/"verified.json") for u in [p,narrow]},
         records=420,people=140,same=118,draws=20000,seed=42,steps=0,api=0,files={p.name:sha(p)for p in out.iterdir()}))
    print(sha(out/"verified.json"))
    for name,mm in extra.items():
        print(name,mm["Q"]["n"],brief_rows(mm["Q"]),pct(mm["Q"]["pairs"]["brief-b0"]))


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==2 and re.fullmatch(r"dreport\w+",sys.argv[1])
    run(ROOT/sys.argv[1])
