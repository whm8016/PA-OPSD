"""A private, offline reader. Structural prompts are shown only under research annotations."""
import json
from collections import Counter
from . import ROOT,DIR
from .deployment_score import MODELS,SEEDS,name
from .ship import pin
from ...tutor_repair.task import rows,read,write,digest,add

LABELS=dict(base="起点 live3",g1_ce="一代 · 示范 CE",g1_fixed="一代 · 固定稿",
     g1_live="一代 · 当前稿",g2_ce="二代 · 示范 CE",g2_fixed="二代 · 固定稿",
     g2_live="二代 · 当前稿",g2_sham="二代 · 等长提示",g2_updated="二代 · 纠错经验")
TOPICS={"1101":"转赠后的总数","1102":"转赠前的差","1120":"四数之和","1125":"等比例放大",
     "2288":"已知两数之和","3261":"两倍少几，求总人数","3817":"减数漏零"}
CHECK={
    "1101":"两人内部转赠，32 块仍是四份。一份 8 块。拿走球的旧题改变总量。",
    "1102":"姐姐少 6，妹妹多 6。差缩小 12，原差为 15。两人合计不变无法替代求差。",
    "1120":"四数和 415。减去 4 和 8 后，两数和为 403。被除数等于除数的四倍加 8，两个 8 都要计入。被除数为 324。",
    "1125":"原式 A = 4B + 3。两边乘 10 得 10A = 4(10B) + 30。新商 4，余 30。",
    "2288":"把被除数表示为 49 个除数加 19。总和去余后是 50 个除数。除数 40，被除数 1979。",
    "3261":"男生 27 人，女生两倍为 30，女生 15 人，所求是全班 42 人。",
    "3817":"减数少了 108，差因此从 14 变到 122。正确减数是错数的 10 倍，原两数是 134 和 120。"
}

def embed(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")

def run(out,score,extra,panel,teacher):
    audit=read(pin(extra,"receipt.json"))
    assert audit["scored"]==digest(pin(score,"samples.jsonl"))
    data=rows(pin(extra,"samples.jsonl"))
    pub=ROOT/"deploy_first01"/"payload"/"public.jsonl"
    assert digest(pub)==read(pin("verify_deploy_first01","verified.json"))["sample_sha"]
    facts={r["i"]:r for r in rows(pin(panel,"rows.jsonl"))}
    labels={"base":LABELS["base"]}
    labels.update({name(a,k):LABELS[a]+" · "+k for a in MODELS for k in SEEDS})
    people={}
    for r in rows(pub):
        i=r["i"]
        p=facts[i]
        prompt=r["public"][-1]["content"]
        now=prompt.split("知识点:")[0].split("]",1)[1].strip().replace("$$","")
        old=[s.split("知识点:")[0].strip().replace("$$","") for s in p["visible"]]
        assert all(s.split("]")[0][1:] in p["results"] for s in old)
        people[i]=dict(i=i,q=r["q"],now=now,old=old,history=p["results"],base=p["base"],own=p["own"],swap=p["swap"],
            prediction=r["prediction"],adapted=p["live3"],public=r["public"],models={},teachers={})
    for t in data:
        r=people[t["i"]]
        assert r["history"]==t["results"] and r["q"]==t["q"] and r["prediction"]==t["prediction"]
        assert t["label"] in labels and t["label"] not in r["models"]
        r["models"][t["label"]]={k:t[k] for k in ("num","draft","why","bits","n","action","handling","strict","old_rem")}
    for t in rows(pin(teacher,"paired.jsonl")):
        if t["i"] in people:
            r=people[t["i"]]
            assert r["history"]==t["results"] and r["q"]==t["q"]
            r["teachers"][t["order"]+"_"+t["arm"]]={k:t[k] for k in ("draft","why","bits","action","num")}
    assert len(people)==52 and all(len(t["models"])==17 and len(t["teachers"])==10 for t in people.values())
    check={}
    for z in labels:
        same=[r for r in people.values() if r["q"]=="1101"]
        other=[r for r in people.values() if r["q"]!="1101"]
        match=lambda x:x["models"][z]["bits"]=="111111"
        check[z]=dict(same=sum(map(match,same)),other=sum(map(match,other)),n=len(people))
        for g in ("same","other"):
            assert check[z][g]==read(pin(score,"summary.json"))[g][z]["pass_all"]
    order=[45,154,26,120,372,400]
    seq=[people[i] for i in order+sorted(set(people)-set(order),key=lambda j:(people[j]["q"],j))]
    for r in seq:add(out/"samples.jsonl",dict(i=r["i"],q=r["q"],models=len(r["models"]),teacher=len(r["teachers"])))
    obj=dict(people=seq,labels=labels,topics=TOPICS,check=CHECK)
    path=out/"逐人复测.html"
    raw=(DIR/"review.html").read_text("utf8")
    assert raw.count("DATA_BUNDLE")==1
    path.write_text(raw.replace("DATA_BUNDLE",embed(obj)),encoding="utf8")
    write(out/"checks.json",dict(sha=digest(path),matrix=check,source=digest(pin(extra,"samples.jsonl")),
        people=52,models=17,student=len(data),teacher=520,api=0))
    print(len(data),len(seq),path.stat().st_size)
