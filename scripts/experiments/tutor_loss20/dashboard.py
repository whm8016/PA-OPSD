"""Build the offline study record with side-by-side, verbatim first answers. Never calls a grader."""
import argparse
import json
import re
import sys
from pathlib import Path
from collections import Counter
from statistics import mean
from . import R, SRC, DEV, read, rows, lines, dump, hidden, sha
from .history_review import JOBS,CONTRASTS
from .report import NAMES,KEYS
from ..dk_teacher128 import qid,card,header
from ..tutor_readout20.audit import bind_hash
from ..tutor_readout20.review import use
from ..tutor_transfer20 import ROOT as TRANSFER
from ..tutor_word20 import ROOT as WORD
from ..dk_teacher128.compare import bootstrap


ORDER=("sft","b0","b1","b2","b3","b4","b5","b8","b6","b7","live","always","select","brief","mask","placebo","r0","r1","history")
METHOD={
 "sft":("420 SFT 起点","无续训","用这次的部署输入和生成批量，重跑第一次 420 人 SFT。"),
 "b0":("正向 KL · 开头三倍","原方案","首八个生成位置权重为 3，其余为 1。"),
 "b1":("正向 KL · 等权","位置","取消开头加权。这是事先确定的主比较。"),
 "b2":("反向 KL · 等权","方向","由学生分布决定哪些词对差距贡献更大。"),
 "b3":("JS · 等权","方向","师生分别向二者的平均分布计算散度，再取平均。"),
 "b4":("JS · 四倍系数","幅度","把 JS 部分整体乘四，检查反传强度的影响。"),
 "b5":("旧题号数字三倍","位置","学生稿里异题编号的数字三倍，不预先判断编号对错。"),
 "b8":("同数位置平移","位置","先定位旧题号，再把权重平移半篇。每份稿子的加权词数保持不变。"),
 "b6":("运算标记三倍","位置","只加权显式运算符和少数运算词，未出现时等权。"),
 "b7":("反向 KL 加熵条件","方向","教师不确定时，在反向 KL 上加一项截断教师分布的正向 KL。"),
 "live":("写错后查卡提醒","教师反馈","本步学生草稿的首个旧题号触发风险规则时，向教师重申成功题号。"),
 "always":("有成功题就提醒","教师反馈","只要有可核实的成功题号，教师始终收到相同内容的提醒。"),
 "select":("教师保留一道题干","历史筛选","保留每条编号、时间和结果，只恢复优先的一条答对题全文。"),
 "brief":("教师只保留简表","历史筛选","去掉教师历史栏的旧题正文，保留编号、时间、正误和原备课。"),
 "mask":("跳过卡外数字","参考监督","参考正文只跳过学生卡外的异题编号数字，保留后文前缀和整个蒸馏分支。"),
 "placebo":("跳过等量普通字","参考监督","同一参考稿跳过相同数量的近邻非数字词元。"),
 "r0":("开头三倍 · 314","采样复核","第二采样种子，开头三倍。"),
 "r1":("等权 · 314","采样复核","第二采样种子，取消开头加权。"),
 "history":("旧联合 · 校准","历史对照","未使用本轮确定性约束，仅校准分析工具。")}
LOCAL=("first_right","outside","never","no_ref","only_wrong","claim_wrong","risk","stale","truncated","empty")
MATH=("E","P","D","U","full","part","wrong_answer")
SEQ=("mean4","history_score","strategy_score","coherence_score","comprehension_score","overall_score")


def checked(tag):
    assert re.fullmatch("[a-z0-9_]+",tag)
    folder=R/tag
    z=read(folder/"verified.json")
    for k,h in z.get("files",z.get("sha",{})).items():
        assert sha(folder/k)==h
    return folder

def attach_signal_checks(signals,probe,odds,word):
    if odds:
        assert probe and re.fullmatch("[a-z0-9_]+",odds)
        path=TRANSFER/odds
        note=read(path/"verified.json")
        assert note["stages"]==read(TRANSFER/probe/"verified.json")["inputs"]
        assert all(sha(path/k)==v for k,v in note["files"].items())
        rank=read(path/"summary.json")["groups"]
        assert set(rank)==set(signals)
        for key,r in rank.items():
            assert r["n"]==85 and r["counts"]["strict"]==signals[key]["judge"]
            signals[key].update(ranked=r["counts"]["odds_both"],same_id=r["counts"]["same_id_correct"],
                                prefer_yes=r["counts"]["all_positive"])
    if word:
        assert odds and re.fullmatch("word[0-9]+",word)
        p=WORD/word
        v=read(p/"verified.json")
        assert v["passed"] and v["n"]==85 and not v["smoke"] and v["bind"]==sha(p/"payload/bind.json")
        assert all(sha(p/k)==h for k,h in v["files"].items())
        arms=read(p/"payload/bind.json")["arms"]
        values=read(p/"summary.json")["groups"]
        assert set(values)=={k["key"] for k in arms}=={"sft","b0","b1"}
        for m in arms:
            key=m["key"]
            assert signals[key]["adapter"]==m["sha"]
            assert all(v["positions"]==340 and v["n"]==85 for v in values[key].values())
            signals[key].update({k:z["strict"] for k,z in values[key].items()})


def math_labels(tags):
    known={}
    for n in tags:
        for r in rows(use(n,"labels.jsonl")):
            key=r["key"]
            m={k:r[k] for k in ("main","disclosure","excerpt","reason")}
            if key in known:
                assert m==known[key]
            known[key]=m
    return known


def math_measures(m):
    return dict(**{n:int(n==m["main"]) for n in "EPDU"},
                full=int(m["disclosure"]=="c"),part=int(m["disclosure"]=="f"),wrong_answer=int(m["disclosure"]=="w"))


def subset(data,k):
    z=Counter()
    for x in data:
        r=x["records"][k]
        assert r["math"] is None or x["text"]
        for name in LOCAL:
            if name in r["flags"]:
                z[name]+=r["flags"][name]
        if r["math"]:
            z["n_math"]+=1
            z.update(math_measures(r["math"]))
    if z["n_math"]!=86:
        for name in MATH:
            z.pop(name,None)
    return dict(z)


def collect(args):
    folder=checked(args.history)
    raw=read(folder/"summary.json")
    keys=[k for k in ORDER if k in raw["groups"]]
    assert set(keys)==set(raw["groups"])
    dev=rows(DEV)
    labels=math_labels(args.labels)
    if not args.preview:
        assert keys==list(ORDER[:-1]) and "source_sha" in raw and args.comparison and args.placement and args.probe
    content={} if not args.comparison else read(checked(args.comparison)/"summary.json")
    results=None if not content else rows(checked(args.comparison)/"responses.jsonl")
    if args.placement:
        grad=read(checked(args.placement)/"summary.json")
    else:
        grad={}
    signals={}
    if args.probe:
        p=TRANSFER/args.probe
        verify=read(p/"verified.json")
        assert sha(p/"summary.json")==verify["summary"]
        signals=read(p/"summary.json")["groups"]
    attach_signal_checks(signals,args.probe,args.odds,args.word)
    official=content.get("analysis",{}).get("all",{})
    stats={}
    cases=[]
    by={k:rows(folder/(k+".jsonl")) for k in keys}
    assert all(len(r)==140 for r in by.values()) and len(dev)==140
    refs={}
    for k in keys:
        src=JOBS[k]
        ans=src/"result/responses.jsonl"
        refs[k]=dict(path=src.as_posix(),hash=sha(ans),verified=sha(src/"verified.json"))
        replies=rows(ans)
        assert all((a["id"],a["text"])==(b["id"],b["content"]) for a,b in zip(by[k],replies,strict=True))
        if k in grad:
            assert grad[k]["verified"]==sha(src/"verified.json")
    for i,x in enumerate(dev):
        if results:
            assert results[i]["id"]==x["id"]
        co=card(x)
        hist=co.pop("可引用历史")
        notes=" · ".join(f"{k} {str(round(v,2)) if isinstance(v,float) else v}" for k,v in co.items())
        case=dict(number=i+1,qid=qid(x),question=header(x),text="image_" not in header(x),
                  diagnosis=x["prediction"],strategy=x["public"][1]["content"].split("教学策略：")[-1].splitlines()[0],
                  notes=notes,history=hist,records={})
        for k in keys:
            r=by[k][i]
            assert r["id"]==x["id"] and r["qid"]==qid(x)
            math=labels.get(bind_hash(qid(x),r["text"])) if case["text"] else None
            if not args.preview:
                assert bool(math)==case["text"],(k,i)
            result=results[i]["responses"].get(k) if results else None
            scores=reason=None
            if result:
                assert r["text"]==result["text"]
                if result["scores"] is not None:
                    f=Path(result["record"]["source"])
                    assert sha(f)==result["record"]["sha"]
                    source=read(f)
                    assert source["scores"]==result["scores"]
                    scores=[result["mean4"],*[source["scores"][v] for v in KEYS]]
                    reason=source.get("reason")
            flags={a:b for a,b in r["flags"].items() if a in LOCAL}
            if math:
                flags.update(math_measures(math))
            case["records"][k]=dict(content=r["text"],n=r["ntokens"],first=r["first"],
                    flags=flags,elapsed=r["since"],refs=r["refs"],math=math,scores=scores,reason=reason)
        cases.append(case)
    assert sum(r["text"] for r in cases)==86
    for k in keys:
        official_row=official.get("arms",{}).get(k)
        local=subset(cases,k)
        if k in grad:
            m=grad[k]
            grads=dict(ce=m["ce_grad"],kd=m["kd_grad"],cos=m["cos"],anti=m["negative_cos"],clipped=m["clipped"],
                       start=m["first8"]["fraction"],nums=m["number"]["fraction"],op=m["operator"]["fraction"])
        else:
            grads=None
        stats[k]=dict(official=official_row,local=local,grad=grads,signal=signals.get(k),name=METHOD[k][0],
                      kind=METHOD[k][1],what=METHOD[k][2])
    assert all(k in keys for k in official.get("arms",{}))
    data=dict(keys=keys,cases=cases,groups=stats,paired=official.get("pairs",{}),preview=args.preview)
    return data,refs


def pair_stats(data):
    out={}
    extra=[("placebo","b0"),("b4","b1"),("b5","b0"),("b8","b1")]
    for a,b in dict.fromkeys([*CONTRASTS,*extra]):
        if not {a,b}<=set(data["keys"]):
            continue
        metrics={}
        for field in (*MATH,*LOCAL):
            choices=[x for x in data["cases"] if field in x["records"][a]["flags"] and field in x["records"][b]["flags"]]
            if not choices:continue
            expected=86 if field in MATH else 140
            if len(choices)!=expected:
                assert data["preview"]
                continue
            diff=[int(x["records"][a]["flags"][field])-int(x["records"][b]["flags"][field]) for x in choices]
            groups=[x["qid"] for x in choices]
            metrics[field]=dict(n=len(diff),qids=len(set(groups)),on=diff.count(1),off=diff.count(-1),delta=sum(diff),
                    change_pp=100*mean(diff),ci_pp=[100*t for t in bootstrap(diff,groups)])
        out[a+"-"+b]=metrics
    return out


def main():
    hidden()
    p=argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("history")
    p.add_argument("--labels",nargs="*",default=[])
    p.add_argument("--comparison")
    p.add_argument("--placement")
    p.add_argument("--probe")
    p.add_argument("--odds")
    p.add_argument("--word")
    p.add_argument("--preview",action="store_true")
    args=p.parse_args()
    assert re.fullmatch("[a-z0-9_]+",args.tag)
    dest=R/args.tag
    dest.mkdir()
    dump(dest/"input.json",vars(args))
    data,refs=collect(args)
    stats=pair_stats(data)
    template=SRC/"review.html"
    s=template.read_text("utf-8")
    assert s.count("__DATA__")==1
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    html=s.replace("__DATA__",payload)
    assert all(x["id"] not in html for x in rows(DEV))
    (dest/"首答逐人对照.html").write_text(html,encoding="utf8")
    dump(dest/"summary.json",dict(groups=data["groups"],pairs=stats,sources=refs))
    dump(dest/"verified.json",dict(n=140,keys=data["keys"],preview=data["preview"],api=0,
        template=sha(template),code=sha(Path(__file__)),files={f.name:sha(f) for f in dest.iterdir()}))
    print("done",args.tag,len(payload),data["keys"],flush=True)

if __name__=="__main__":
    main()
