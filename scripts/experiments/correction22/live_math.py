"""Counterfactual on-policy check. Read the frozen teacher at the DK splice and a verifiable mathematical contrast."""
import re,shutil,sys,math
from pathlib import Path
from itertools import product
from functools import lru_cache
from . import R,ARMS,P,BASE,SRC,UUID,read,rows,lines,dump,sha,hidden,qid
from .panel import common,bind,get_plan,with_note
from .launch import run
from .localmath import contrast
from .decisions import audit
from .data import make_fit
from .revisit import cases
from .compare import summary,bootstrap
from .edit import decode
from ..expert21 import prompt,encode

SPEC=R/"实际算式复查.md"
SOURCE=R/"kl_fit02"
PAIR={
 2:("比原来少了10","只有原来十分之一","去掉个位零使减数除以十，不能减十。"),
 7:("被减数和差都缩小了10倍","减数缩小为原来的十分之一","被减数不变，只有减数缩小为原来的十分之一。"),
 11:("你再减去顶角 80°","你再除以 2","两个底角之和要均分，不应再减顶角。"),
 13:("108 等于原来那个“0”代表的数字是多少？","108 等于减数原来大小的十分之九，对吗？","差增加量为原减数减去原减数的十分之一。"),
 18:("两条斜边（也就是两个直角边）","两条直角边","直角三角形只有一条斜边。只比名称，不断言图形类别。"),
 23:("数量不会改变","数量也要扩大到原来的十倍","两数同时乘十，原有非零余数也乘十。"),
 26:("数量加起来","数量乘起来","每种巧克力可配任意一种水果糖，选择数相乘。"),
 30:("2019 = (被除数 - 19) + 除数","2000 = (被除数 - 19) + 除数","两数之和减十九，应得两千。"),
 31:("现在是蛋君和蛋妹一共的‘2倍’","现在是蛋妹的‘2倍’","蛋君的数量减六后是蛋妹的两倍。"),
 46:("674、523、586、585、757、299、200","741、232、868、585、579、992、009","比较末三位，检查全部七组。"),
 55:("百位（2）、十位（4）和个位（5）","百万位（2）、万位（4）、百位（8）和个位（5）","从右往左的第 1、3、5、7 位同组。只核这一组。"),
 56:("1个变6个就少3个","差1个变差4个就多差3个","每人多发一颗，短缺从一颗变四颗。"),
 72:("哪一条边变长了？哪一条边变短了？","四条边长度不变，高变短了吗？","木框边长固定，垂直高度减小。"),
 78:("把两个线段的长度相乘得出菱形面积","把两条对角线的长度相乘再除以二得出菱形面积","针对已给两条对角线的旧题，只查公式，不假定学生过程。"),
 86:("另外两个角（包括顶角和另一个底角）一共应该是多少度","顶角应该是多少度","使所问的角对应后文的总和减两底角。"),
 92:("牛牛就是3份，总共是多少份呢","牛牛就是3份少8张，对吗","丁丁一份，牛牛为三份少八张。"),
 94:("有5对是","有3对是","其余三条侧棱各对应一对顶点。只查对数，后续奇偶论证仍错。"),
 103:("任意四个数字","去掉一个三的倍数之后剩下的四个数字","总和二十一，删掉的数必须是三的倍数，含零。"),
 105:("14-122=108","122-14=108","正的增加量等于新差减原差。"),
 107:("每一行都要求至少要有一顶帐篷","每一行的帐篷数要看这一行的标数","行数是否为零要看图，不能断言各行有帐篷。"),
 118:("你发现 80+80 还剩下多少度吗？","你发现 180-80 还剩下多少度吗？","从三角形内角和中扣一次顶角，求两个底角和。"),
 121:("122 = 100 - 几","122 = 14 + 减数减少的量","差的增加量是减数减少的量，正确差是十四。只检验等式。"),
}
SKIP={
 1:"缺图，不能确认 AE 的对应底。",
 4:"题目答案与错误加式碰巧同为六，补回的对象歧义，难单独验证。",
 29:"缺数表图片，不能断言每一行都等长。",
 33:"理由称长和宽均直接给出，实际只给长和两边之差。",
 42:"段落含多个图形和错误对应，理由另设同底等高条件，缺图不校准。",
 57:"缺图，不知道长边与剪刀的方向。",
}

@lru_cache(maxsize=1)
def controls():
    # Build plain grammatical reminders, using only wording and total token count.
    a=["请读题，","请认真读题，","请先读一遍题目，","请仔细阅读这道题的题目，"]
    b=["理清题意。","看清条件和问题。","找出已知条件和题目要求。","看看题里说了什么，想想题目要求的是什么。"]
    c=["","再想一想。","再核对一次题目。","再逐句核对题目中的条件。","之后再把列出来的条件与原来的题目逐一核对。"]
    d=["给出提示。","请学生再试试。","请学生尝试下一步。","请用简洁的提问引导学生自己尝试下一步。","请鼓励学生先说出自己的想法，再独立尝试下一步并自己完成。"]
    choice={}
    for t in product(a,b,c,d):
        text="".join(t)
        choice.setdefault(len(encode(text)),text)
    more=["再看看题中说了什么，提醒学生一步一步想一想。","再把题目读一遍，提醒学生说清楚每一步的想法。","如果学生有困难，就请他再读一读题目，想一想怎样开始，试着用自己的话说出第一步。"]
    for v in list(choice.values()):
        for w in more:
            choice.setdefault(len(encode(v+w)),v+w)
    return choice

def neutral(teacher,why):
    n=len(prompt(with_note(teacher,why)))
    opt=controls()
    delta=len(encode(why))
    candidates=sorted(opt,key=lambda j:abs(j-delta))
    r=next(opt[j] for j in candidates if len(prompt(with_note(teacher,opt[j])))==n)
    assert r!=why
    return r

def choose(i,t,e,teacher):
    assert e["type"]=="数学"
    if i in SKIP:return dict(skip=SKIP[i])
    old,new,note=PAIR[i]
    seq=t["draft"]["tokens"]
    j=contrast(seq,old,new)
    a,b=e["quote"]["chars"]
    assert j["chars"][0]<b and j["chars"][1]>a
    assert t["draft"]["content"].count(old)==1
    k=e["k"]
    assert seq[k]==e["b"] and seq[k]!=e["a"]
    data={"splice":dict(k=k,old=e["b"],new=e["a"],before=decode([e["b"]]),after=decode([e["a"]])),
          "local":j}
    why=e["why"]
    for m in data.values():
        assert m["k"]<len(seq) and m["old"]==seq[m["k"]]
        m["literal"]=bool(m["after"].strip() and m["after"] in why)
        m["fragment"]="\ufffd" in (m["before"]+m["after"])
    return dict(data=data,note=note,why=why,control=neutral(teacher,why),quote=e["quote"]["quote"],
        same=(k,e["a"],e["b"])==(j["k"],j["new"],j["old"]))

def collect():
    orig=make_fit()
    assert rows(SOURCE/"payload/fit.jsonl")==orig
    assert get_plan()["fit"]==[x["id"] for x in orig]
    raw=rows(SOURCE/"result/rollouts.jsonl")
    assert sha(SOURCE/"result/rollouts.jsonl")==read(SOURCE/"returned.json")["files"]["result/rollouts.jsonl"]
    records=[];tasks=[]
    for i,(x,u,v) in enumerate(zip(orig,raw,audit(SOURCE),strict=True)):
        d=SOURCE/"live"/f"{i//4+1:02d}"
        r=read(d/"reviews.json")[i%4]
        t=read(d/"tasks.json")[i%4]
        assert t["id"]==u["id"]==x["id"] and t["draft"]["tokens"]==u["tokens"]
        assert i==v["i"]==u["i"] and v["accepted"]==u["accepted"]
        e=r["outcome"].get("edit")
        assert r["key"]==v["key"] and x["public"]!=x["teacher"]
        n=u["k"];seq=u["tokens"]
        active=u["kl_path"]
        if v["accepted"]:
            assert active==seq[:n+1] and e and e["k"]==n
            teach=with_note(x["teacher"],e["why"])
        else:
            assert n==0 and active==seq
            teach=x["teacher"]
        assert prompt(teach)==u["teacher"] and prompt(x["public"])==u["prompt"]
        assert n==u["kl"]["cut"] and u["kl"]["count"]==len(active)-n
        case=dict(id=x["id"],i=i,q=qid(x),image=v["image"],key=v["key"],approved=v["accepted"],
                  category=v["verdict"],k=n,count=len(active)-n,math=bool(e and e["type"]=="数学"))
        task=dict(id=x["id"],i=i,public=x["public"],teacher=x["teacher"],active=teach,
                  path=active,first=n,cuts={})
        if case["math"]:
            z=choose(i,t,e,x["teacher"])
            case.update(z)
            if "data" in z:
                task.update(generic=with_note(x["teacher"],z["control"]),feedback=with_note(x["teacher"],z["why"]))
                assert len(prompt(task["generic"]))==len(prompt(task["feedback"]))
                for kind,b in z["data"].items():
                    k=b["k"]
                    b["covered"]=n<=k<len(active) and active[:k]==seq[:k]
                    b["trained_with_reason"]=v["accepted"] and b["covered"]
                    if b["covered"]:assert u["kl"]["gradient"][k]>0
                    task["cuts"][kind]=seq[:k]
        tasks.append(task);records.append(case)
    assert {y["i"] for y in records if y["math"]}==set(PAIR)|set(SKIP) and not set(PAIR)&set(SKIP)
    return records,tasks
