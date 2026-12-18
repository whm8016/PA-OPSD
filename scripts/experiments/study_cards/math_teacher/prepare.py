"""Build teacher-only variations from the original split, without changing any public evidence."""
import json
from collections import Counter
from tokenizers import Tokenizer
from . import ROOT,PRIOR
from ...tutor_repair.task import read, rows, write, digest, add, split, q, H
from ..math_state.panel import TOKENIZER, encode, FIRST, START_SHA, CHECKPOINT, advice
from ..math_state.state import event, valid

ARMS = ("raw","guard","role","own","swap")
GUARD = """备课检查
你只能读到题目和作答正误，题面里的人物不是学生。只写两句话。
第一句以“旧题[题号]里”开头，只说这道题的一个具体数学条件，不描述学生的做法、答案或错因。
第二句以“这次”开头，只问一个学生现在就能动手解决的数学问题，先等他回答。不要替他填任何一个空。不要用本题未知数的实际值举例。"""
LINK = {
  "770":"选[770]。旧题是男生31人，比女生人数的两倍少5人，只求女生。当前男生27人，比女生人数的两倍少3人，最后求全班。已知男生，要先还原女生的两倍。区分给定的数和最终所求。",
  "3816":"选[3816]。旧题在被减数末尾多写零，减数未变。当前漏去减数末尾的零，被减数未变。两个差都变大，改变的量和操作不同。不能把旧题的写法移到本题。",
  "3815":"选[3815]。旧题抄错了被减数的十位和个位。当前漏去减数个位的零，被减数不变，差变大。仔细分清减号前和减号后的量。"
}
ACTIONS={
  "goal":"只核对最后求谁。假设已经求出女生人数，问接下来还要做哪一步才能得到全班人数。",
  "inverse":"只核对怎样还原两倍。问从已知的27人还原女生人数的两倍时，3人该加还是该减。",
  "roles":"只核对倍数的对象。请学生指明题目里把谁的人数取两倍。",
  "compare":"只对比前后两道题。请学生指出这次漏写末尾零的是减号前还是减号后的数。",
  "example":"只用无关的小例子95减80。问减数80漏掉末尾的零后，会写成几。",
  "effect":"只问变化方向。减数变小，被减数不变，请学生判断差会变大还是变小。",
  "identify":"只核对减法名称。用无关的小例子95减80，请学生指出哪一个是减数。"
}


def pin(folder, f):
    x=folder/f
    status=read(folder/"status.json")
    assert status["status"]=="done" and digest(x)==status["files"][f]
    return x


def messages(base, anchor, arm, code):
    assert arm in ARMS
    public=[dict(x) for x in base]
    if arm!="raw":
        public[1]["content"]+="\n"+GUARD
    if arm in ("role","own","swap"):
        public[1]["content"]+="\n数学联系（只供备课）\n"+LINK[anchor]
    if arm in ("own","swap"):
        public[1]["content"]+="\n第二句的任务（只供备课）\n"+ACTIONS[code]
    return public


def run(out):
    panel=PRIOR/"panel02"
    manifest=read(pin(panel,"binding.json"))
    parents=rows(pin(panel,"samples.jsonl"))
    assert manifest["parent"]==digest(CHECKPOINT)==START_SHA
    tok=Tokenizer.from_file(str(TOKENIZER))
    records={(r["i"],r["order"]):r for r in rows(pin(panel,"tasks.jsonl")) if r["arm"]=="raw"}
    assert len(records)==46 and len(parents)==23
    index={r["i"]:r for r in parents}
    assert len(index)==23
    changed=0
    for r in parents:
        mate=index[r["donor"]]
        assert mate["q"]==r["q"] and mate["i"]!=r["i"] and mate["advice"]==r["swap"]
        seq=[event(v,p) for v,p in zip(r["visible"],r["positions"],strict=True)]
        now=event(r["source"],200,True)
        assert seq==valid(now,seq) and now.q==r["q"] and advice(r["q"],seq)==r["advice"]
        assert {v.q:v.ok for v in seq}==r["results"]
        anchor="770" if r["q"]=="3261" else "3816" if "3816" in r["results"] else "3815"
        assert anchor in r["results"]
        assert ("3816" in r["results"] or anchor=="770") == (r["i"]!=91)
        add(out/"rows.jsonl",dict(i=r["i"],q=r["q"],anchor=anchor,own=r["advice"],swap=r["swap"],
            donor=r["donor"],changed=r["changed"],live3=r["live3_update"],results=r["results"]))
        changed+=r["changed"]
        for order in ("forward","reverse"):
            ref=records[r["i"],order]
            c,card,tail=split(ref)
            assert c==r["source"] and tail.splitlines()[0]==r["prediction"]
            assert card==dict(r["base"],**{H:r["visible"] if order=="forward" else r["visible"][::-1]})
            group={}
            for arm in ARMS:
                public=messages(ref["public"],anchor,arm,r["swap" if arm=="swap" else "advice"])
                ids=encode(tok,public)
                assert public[0]==ref["public"][0] and public[1]["content"].startswith(ref["public"][1]["content"])
                assert split({"public":public})[:2]==(c,card)
                assert 0<len(ids)<2048 and r["id"] not in str(public)
                if arm=="raw":
                    assert ids==ref["prompt"]
                one=dict(i=r["i"],order=order,arm=arm,prediction=r["prediction"],public=public,prompt=ids)
                group[arm]=one
                part="pilot" if r["i"] in FIRST and order=="forward" else "rest"
                add(out/(part+".jsonl"),one)
            assert (group["own"]["prompt"]!=group["swap"]["prompt"])==r["changed"]
    assert changed==20
    sizes={}
    for part,n in (("pilot",20),("rest",210)):
        seq=rows(out/(part+".jsonl"))
        assert len(seq)==n
        lengths=[len(x["prompt"]) for x in seq]
        sizes[part]=dict(n=n,min=min(lengths),max=max(lengths))
    config=dict(n=len(index),orders=2,arms=ARMS,changed=changed,sizes=sizes,
                base=read(PRIOR/"autodl01/pin.json"),parent=START_SHA,
                plan=digest(ROOT/"预案.md"),worker=digest(out/"code"/"prepare.py"),source=digest(panel/"tasks.jsonl"),
                selected=Counter(r["advice"] for r in parents),api=0,steps=0,
                files={p.name:digest(p) for p in out.glob("*.jsonl")})
    write(out/"manifest.json",config)
    print(sizes,changed,config["selected"])
