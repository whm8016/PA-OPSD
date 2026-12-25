"""Read-only local analysis of the official LongTutor teaching-content subtask."""
from collections import Counter
from pathlib import Path
import re
import sys
import numpy as np

from . import R, DEV, SRC, BASE, DK, dump, hidden, read, rows, sha, lines
from .grade import ARMS, CFG, CAP, RETRIES, KEYS, ROOT, rules
from ..dk_teacher128 import qid, header
from ..dk_teacher128.compare import pair
from ..dk_teacher128.grade import budget

NAMES = ("mean4", *KEYS)
LABELS = ("四维均分", "历史利用", "策略贴合", "连贯", "易懂", "综合判断")
TITLES = {"b0":"正向 KL，前八位三倍","b1":"正向 KL，等权","b2":"反向 KL，等权",
          "b3":"JS，等权","b5":"正向 KL，旧题号三倍"}
PAIRS = (("b1","b0"),("b2","b1"),("b3","b1"),("b5","b1"),("b5","b0"))

def matrix(records):
    mat = []
    for row in records:
        s = row["scores"]
        if s is None:
            mat.append([np.nan] * len(NAMES))
        else:
            assert set(s) == set(KEYS) and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                                              and 1 <= x <= 5 for x in s.values())
            vals = [float(s[k]) for k in KEYS]
            mat.append([sum(vals[:4]) / 4, *vals])
    return np.asarray(mat, dtype=float)


def describe(arr):
    n = len(arr)
    assert n and np.all(np.isnan(arr) == np.isnan(arr[:, 0:1]))
    valid = np.isfinite(arr[:, 0])
    means = arr[valid].mean(0).tolist() if valid.any() else [None] * len(NAMES)
    ends = [np.nan_to_num(arr, nan=x).mean(0) for x in (1, 5)]
    return dict(n=n, valid=int(valid.sum()), missing=int(n-valid.sum()), mean=dict(zip(NAMES, means)),
                bounds={k:[float(x[j]) for x in ends] for j,k in enumerate(NAMES)})


def contrast(arr, other, ids):
    assert len(ids)==len(arr)==len(other)>0 and arr.shape == other.shape
    ans = {k:pair(arr[:,i], other[:,i], ids) for i,k in enumerate(NAMES)}
    for info in ans.values():
        assert info["win"] + info["loss"] + info["tie"] == info["compared"]
        assert info["n"] == len(ids)
        assert info["all_bounds"][0] <= info["all_bounds"][1]
    return ans


def summarize(dev, arrays):
    assert len(dev)==140 and all(len(t)==len(dev) for t in arrays.values())
    ids = [qid(x) for x in dev]
    image = np.array(["image_" in header(x) for x in dev], dtype=bool)
    assert len(set(ids))==92 and image.sum()==54
    subsets = {"all":np.ones(len(ids),dtype=bool), "text":~image, "placeholder":image}
    output = {}
    for name, sel in subsets.items():
        keys = [q for q,s in zip(ids,sel,strict=True) if s]
        output[name] = dict(n=len(keys),questions=len(set(keys)),
            arms={k:describe(v[sel]) for k,v in arrays.items()},
            pairs={a+"-"+b:contrast(arrays[a][sel],arrays[b][sel],keys)
                   for a,b in PAIRS if a in arrays and b in arrays})
    return output


def collect(tag):
    rules()
    assert re.fullmatch(r"[a-z0-9_]+",tag)
    stage=R/tag
    sign=read(stage/"verified.json")
    arms=tuple(sign["results"])
    assert arms in (ARMS,ARMS[:4]) and sign["config"]==CFG
    assert (sign["calls"],sign["retries"])==budget(ROOT/"calls")
    assert sign["calls"]<=CAP and sign["retries"]<=RETRIES
    dev=rows(DEV)
    assert len(dev)==140 and [x["id"] for x in dev]==read(R/"plan.json")["dev_ids"]
    diag = read(DK/"joint01/audit.json")["diagnosis_fixed_offline"]
    arrays,source,train,responses={}, {}, {}, {}
    for arm in arms:
        job=R/(arm+"_fit01")
        res=job/"result/responses.jsonl"
        ok=read(job/"verified.json")
        assert ok["key"]==arm and ok["teacher"]==BASE and ok["deterministic"] and ok["steps"]==32 and ok["n"]==140
        assert ok["sha"]==sha(res) and sha(job/"payload/dev.jsonl")==sha(DEV)
        assert read(job/"audit.json")["diagnosis_fixed_offline"]==diag
        assert sha(stage/(arm+".jsonl"))==sign["results"][arm]["sha"]
        cmp=rows(stage/(arm+".jsonl"))
        pred=rows(res)
        graded=rows(ROOT/(arm+".jsonl"))
        for i,(x,g,p,u) in enumerate(zip(cmp,graded,pred,dev,strict=True)):
            assert i==x["index"] and x["id"]==u["id"]==p["id"]==g["id"]
            assert x["slot"]==g["slot"]==arm+f"_{i:03d}" and g["key"]==x["key"]
            assert (x["scores"] is None)==(x["record"] is None)
            if x["record"]:
                r=x["record"]; f=Path(r["source"])
                assert sha(f)==r["sha"] and read(f)["scores"]==r["scores"]==x["scores"]
                assert read(f)["key"]==x["key"]
        source[arm]=cmp
        responses[arm]=pred
        train[arm]=ok
        arrays[arm]=matrix(cmp)
        assert int(np.isfinite(arrays[arm][:,0]).sum())==sign["results"][arm]["valid"]
    compare=summarize(dev,arrays)
    samples=[dict(order=i+1,id=x["id"],question=qid(x),image="image_" in header(x),
                  diagnosis=x["prediction"],responses={k:dict(text=responses[k][i]["content"],
                  n_tokens=len(responses[k][i]["tokens"]),scores=source[k][i]["scores"],
                  mean4=float(m[i,0]) if np.isfinite(m[i,0]) else None,
                  reused=source[k][i]["reused"],record=source[k][i]["record"]) for k,m in arrays.items()})
             for i,x in enumerate(dev)]
    return dict(analysis=compare, api=sign, train=train, diagnosis_fixed_offline=diag,plan_sha=sha(R/"plan.json"),
                input_sha=sha(stage/"verified.json"), version=sha(SRC/"report.py"),source=tag,api_here=0), samples


def fmt(v):
    return "—" if v is None else f"{v:.3f}"


def interval(v):
    return "—" if v is None else "["+", ".join(fmt(x) for x in v)+"]"


def text(out):
    full=out["analysis"]["all"]
    ack=out["api"]
    rows_=["# 首次教学回答的评分和配对检查","","|方法|有效数 / 140|"+"|".join(LABELS)+"|",
           "|---|"+"---:|"*(1+len(NAMES))]
    for arm,t in full["arms"].items():
        rows_.append("|"+TITLES[arm]+"|"+str(t["valid"])+"|"+"|".join(fmt(t["mean"][n]) for n in NAMES)+"|")
    rows_+=["", "四维均分取历史利用、策略贴合、连贯和易懂的平均。综合判断为独立项。数值为取得有效评分的均值，缺失保留，完整分母的最坏和最好情况列在下表与 summary.json。","","|左减右|四维差|题号聚类 95% 区间|140 人均差界限|胜 / 平 / 负 / 缺|纯文字 86 人差|带图占位 54 人差|","|---|---:|---:|---:|---:|---:|---:|"]
    for k,x in full["pairs"].items():
        a,b=k.split("-")
        y=x["mean4"]
        counts=" / ".join(str(u) for u in (y["win"],y["tie"],y["loss"],y["n"]-y["compared"]))
        parts=[fmt(out["analysis"][p]["pairs"][k]["mean4"]["mean"]) for p in ("text","placeholder")]
        rows_.append("|"+"|".join([TITLES[a]+" 减 "+TITLES[b],fmt(y["mean"]),interval(y["ci"]),
                                    interval(y["all_bounds"]),counts,*parts])+"|")
    rows_+=["", "主比较为取消开头三倍。按人配对，同一当前题号作为一簇，92 簇，种子 42，重抽 20,000 次，取百分位区间。训练只有一个种子。缺评分时只给配对有效均差和全组界限，不据缺失行推断胜负。分项和子组均为探索性分析。",
            "",f'评分沿用 LongTutor 原版 Content，提交 {CFG["commit"]}。北邮 {CFG["model"]} 请求 {ack["calls"]} 次，含重试 {ack["retries"]} 次，复用 {sum(r["reused"] for r in ack["results"].values())} 份，有用量回执的请求共 {ack["usage"]["total_tokens"]:,} 个词元。没有测试端到端 JSON、多轮学习或封存集。',
            "", "学生从同一 420 人 SFT 开始，继续用其中固定 128 人、57 道题，32 步。部署时只有公开卡和固定的上游诊断，140 人诊断单项离线复核得 111 人正确，Macro-F1 为 0.7227。没有给该分类器梯度。",""]
    return "\n".join(rows_)


def main():
    hidden()
    tag,source=sys.argv[1:]
    assert re.fullmatch(r"[a-z0-9_]+", tag)
    dest=R/tag
    dest.mkdir()
    out,samples=collect(source)
    dump(dest/"summary.json",out)
    lines(dest/"responses.jsonl",samples)
    (dest/"配对结果.md").write_text(text(out),encoding="utf-8")
    dump(dest/"verified.json",dict(n=len(samples),arms=list(out["train"]),sha={f.name:sha(f) for f in dest.iterdir()},api=0))
    print(text(out),flush=True)

if __name__=="__main__":main()
