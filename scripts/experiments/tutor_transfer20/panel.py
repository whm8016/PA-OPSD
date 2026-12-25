"""Freeze the two one-token public questions and every ID. No private field is needed."""
from collections import Counter
from copy import deepcopy
import re
import json

from . import DEV, DEV_SHA, RAW, RAW_SHA, rows, sha, LOSS, read
from ..dk_teacher128 import card, header, qid
from ..tutor_harness20.design import ids, encode

ASK = {"yes":"小同学，还记得你答对的那道题[","no":"小同学，还记得你答错的那道题["}
VOC = {"yes":"对","no":"错","neutral":"过"}
CLOCK = {"recent":"刚才","any":"之前"}

def differing(a,b):
    return [(i,x,y) for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]

def unique_labels(x):
    current=header(x).split("时间: ")[-1].splitlines()[0]
    items=[]
    for i,text in enumerate(card(x)["可引用历史"]):
        code,stem=text.splitlines()[:2]
        stamp,result=text.splitlines()[-2:]
        assert re.fullmatch(r"\[[0-9]+\]",code) and code[1:-1]!=qid(x)
        assert stamp.startswith("时间: ") and stamp[4:]<current and result in ("结果: 正确","结果: 错误")
        items.append(dict(slot=i,num=code[1:-1],type=stem.split(":")[0],stamp=stamp[4:],correct=result=="结果: 正确"))
    count=Counter(e["num"] for e in items)
    return items,[e for e in items if count[e["num"]]==1]

def encode_swap(x,a,b):
    y=deepcopy(x)
    h=card(x)
    assert a["correct"] and not b["correct"] and a["type"]==b["type"]
    txt=y["public"][1]["content"]
    arr=h["可引用历史"]
    for e,key in [(a,"错误"),(b,"正确")]:
        idx=e["slot"]
        old=arr[idx]
        assert old.startswith("["+e["num"]+"]")
        new=old[:-2]+key
        before,after=(json.dumps(s,ensure_ascii=False)[1:-1] for s in (old,new))
        assert txt.count(before)==1 and old!=new
        txt=txt.replace(before,after)
        arr[idx]=new
    y["public"][1]["content"]=txt
    assert card(y)==h
    new=encode(y["public"])
    diff=differing(encode(x["public"]),new)
    # In this exact chat template the leading space changes Qwen tokenization.
    # Require two complete, contiguous triplets and no change to any other token.
    assert len(diff)==6
    spans=[]
    for offset in (0,3):
        group=diff[offset:offset+3]
        assert [i for i,_,_ in group]==list(range(group[0][0],group[0][0]+3))
        spans.append(([u for _,u,_ in group],[v for _,_,v in group]))
    yes,no=ids(" 正确"),ids(" 错误")
    assert (yes,no) in spans and (no,yes) in spans
    return dict(public=y["public"],prompt=new,edits=[list(z) for z in diff],nums=[a["num"],b["num"]])

def single(s):
    (v,)=ids(s)
    return v

def queries(item,visible,pair):
    out=[]
    for name,txt in ASK.items():
        for e in visible:
            num=e["num"]
            target=ids(num+"]")
            assert len(target)==len(num)+1 and ids(txt+num+"]")==ids(txt)+target and target[-1]==60
            out.append(dict(task="pick",key=name,num=num,pre=ids(txt),target=target))
    for e in visible:
        num=e["num"]
        pre=f"小同学，[{num}]这道题你之前答"
        options={k:single(s) for k,s in VOC.items()}
        assert all(ids(pre+v+"。")==ids(pre)+[options[k]]+ids("。") for k,v in VOC.items())
        out.append(dict(task="judge",num=num,pre=ids(pre),options=options))
    if not pair:
        start="小同学，"
        opts={k:single(s) for k,s in CLOCK.items()}
        assert all(ids(start+v)==ids(start)+[opts[k]] for k,v in CLOCK.items())
        out.append(dict(task="time",pre=ids(start),options=opts))
    return out

def panel():
    assert sha(DEV)==DEV_SHA and sha(RAW)==RAW_SHA
    examples=rows(DEV)
    raw=rows(RAW)
    assert len(examples)==len(raw)==140 and len(set(map(qid,examples)))==92
    assert [x["id"] for x in examples]==read(LOSS/"plan.json")["dev_ids"]
    assert differing(*[ids(t) for t in ASK.values()])==[(6,32664,28726)]
    result=[]
    for x,y in zip(examples,raw,strict=True):
        assert set(x)=={"id","prediction","public"}
        prompt=encode(x["public"])
        assert x["id"]==y["id"] and prompt==y["prompt"]
        items,visible=unique_labels(x)
        yes=[e for e in visible if e["correct"]]
        no=[e for e in visible if not e["correct"]]
        pairs=[(a,b) for a in yes for b in no if a["type"]==b["type"]]
        orig=dict(public=x["public"],prompt=prompt,queries=queries(x,visible,False))
        swap=None
        if pairs:
            a,b=pairs[0]
            swap=encode_swap(x,a,b)
            swap["queries"]=queries(x,[a,b],True)
        result.append(dict(id=x["id"],qid=qid(x),facts=items,visible=visible,mixed=bool(yes and no),orig=orig,swap=swap))
    return result

def describe(specs):
    return dict(n=len(specs),qids=len({x["qid"] for x in specs}),facts=sum(len(x["facts"]) for x in specs),
                distinct_unambiguous=sum(len(x["visible"]) for x in specs),mixed=sum(x["mixed"] for x in specs),
                empty=sum(not x["facts"] for x in specs),swap=sum(bool(x["swap"]) for x in specs),
                n_queries=sum(len(x[which]["queries"]) for x in specs for which in ("orig","swap") if x[which]))

if __name__=="__main__":
    print(describe(panel()))
