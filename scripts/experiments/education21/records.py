import json, re, hashlib, math
from pathlib import Path
from collections import defaultdict
from itertools import groupby

from scripts.experiments.study_cards.classifier_content import unpack
from scripts.experiments.diagnoser_evidence.evidence import fields

ROOT=Path("outputs/pa_opsd")
OUT=ROOT/"education21_20261220_r1"
PANEL=ROOT/"pedagogical_planning/structure128_20261220_r1/data01/panel.json"
TRAIN=ROOT/"gold_evidence_first/inputs_v1/sft_memory_first.jsonl"
TABLE=ROOT/"student_state_research/20261218_r1/handoff03/release/items.jsonl"
EXPECTED={
    PANEL:"6b9a8ee41a4de3d38c22aFC970D298B7D1864A1C2053E341BDBCA14D51C4AE26".lower(),
    TRAIN:"dd01134a0c0b3065e37dec64027de975c0e77e71c63e5721ac70004fff346fbf",
    TABLE:"022f8a418edeb3a13136e5e6a356470f101bef307fa67dbc5ebfc09bd756c913",
}
DEMANDS={
    "倍数":r"倍", "总量":r"共|合计|和是|总数", "转交":r"送给|分给|给了|转给|给.*?后",
    "移出":r"拿走|取出|用去|卖出|吃掉|运走|减少", "移入":r"放入|又来|增加|运进|添上",
    "比较":r"多|少|差|超过|相距", "余数":r"剩|余", "比例":r"百分|%|％|比例|分之",
    "平均":r"平均|每[个辆人天]|等分", "反推":r"原有|原来|起初|最初",
    "范围":r"最多|最少|至少|至多|不超过|最大|最小", "反向":r"反而|反比",
    "面积":r"面积", "周长":r"周长", "回路":r"往返|相遇|追及|同时出发",
    "位值":r"十位|百位|个位|末尾|数位", "数数":r"多少种|几种|多少个|几个",
    "整除":r"约数|倍数|整除|因数", "先后":r"先.+再|先.+后|先.+然后"
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def inputs():
    for path,value in EXPECTED.items():
        assert sha(path)==value,(path,sha(path),value)
    fit=json.loads(PANEL.read_text(encoding="utf8"))["fit"]
    rows={}
    for line in TRAIN.open(encoding="utf8"):
        r=json.loads(line)
        rows[r["sample_id"]]=r["messages"][1]
    assert len(set(fit))==len(fit)==128 and len(rows)==420 and set(fit)<=set(rows)
    assert len({i.split("||")[0] for i in fit})==128
    table={e["question_id"]:e for e in map(json.loads,TABLE.open(encoding="utf8"))}
    people=[]
    for u,sid in enumerate(fit):
        assert rows[sid]["role"]=="user"
        c,h=unpack({"messages":[{},rows[sid]]})
        assert len(h)==199
        cur=event(u,200,c,table)
        older=[event(u,j,x,table) for j,x in enumerate(h,1)]
        times=[v["t"] for v in older+[cur]]
        assert times==sorted(times)
        people.append(dict(u=u,sample_id=sid,cur=cur,h=[x for x in older if x["t"]<cur["t"]]))
    return people

def event(u,j,x,table):
    a=fields(x)
    q=a["qid"]
    info=table[q]
    assert a["result"] in ("正确","错误") and a["date"]
    stem=x.split("\n知识点:")[0].split("\n",1)[1].split("\nA:")[0]
    stem=stem.replace("$","")
    cluster=info["cluster"]
    return dict(u=u,j=j,q=q,t=a["date"].isoformat(timespec="microseconds"),
                y=int(a["result"]=="正确"),body=stem,kind=info["kind"],image=info["has_image"],
                leaves=tuple(info["leaves"]),paths=tuple(info["paths"]),cluster=cluster,
                k=int(hashlib.sha256(cluster.encode()).hexdigest(),16)%4,math=info["math"],
                cues=tuple(key for key,expr in DEMANDS.items() if re.search(expr,stem)))

def first(events,blocked=None):
    seen=set()
    for t,grp in groupby(events,key=lambda x:x["t"]):
        batch=[e for e in grp if e["k"]!=blocked and e["cluster"] not in seen]
        if not batch:continue
        seen.update(e["cluster"] for e in batch)
        yield sorted(batch,key=lambda x:(x["q"],x["j"]))

def static(x):
    body=x["body"]
    z={"kind="+x["kind"]:1., "img":float(x["image"]), "size":math.log1p(len(body)),
       "numbers":math.log1p(len(re.findall(r"\d+",body)))}
    for path in x["paths"]:
        parts=path.split(" > ")
        for i in range(1,len(parts)+1):
            z["p="+"@".join(parts[:i])]=1.
    for word in ("多少","下列","正确","错误","填入","等于","如果","可能"):
        z["ask="+word]=float(word in body)
    return z

def relation(x):
    m=x["math"]
    z={"cue="+c:1. for c in x["cues"]}
    z["coded"]=float(bool(m))
    if m:
        for name in ("op","condition","goal_key"):
            z[name+"="+str(m[name])]=1.
    return z

def evidence(keys,index):
    ids=set()
    for k in keys: ids.update(index.get(k,()))
    return sorted(ids)

def counts(pref,ids,truth,mu):
    n=len(ids)
    w=sum(truth[i] for i in ids)
    return {pref+"n":math.log1p(n),pref+"wins":math.log1p(w),
            pref+"losses":math.log1p(n-w),pref+"empty":float(n==0),
            pref+"rate":5*((w+5*mu)/(n+5)-mu)}

def replay(p,blocked=None):
    from datetime import datetime
    attempts={}
    by_skill=defaultdict(list)
    by_cue=defaultdict(list)
    by_op=defaultdict(list)
    recent=[]
    wins=0
    for batch in first(p["h"],blocked):
        n=len(attempts)
        mu=(wins+4)/(n+5)
        prior={"B:mu":5*mu,"B:total":math.log1p(n),"B:cold":float(not n),
               "B:recent":5*((sum(t[1] for t in recent[-3:])+mu)/(1+min(len(recent),3))-mu),
               "B:interval":math.log1p((datetime.fromisoformat(batch[0]["t"])-datetime.fromisoformat(recent[-1][0])).total_seconds()/3600) if recent else 0.}
        for x in batch:
            leaf=counts("C:",evidence(x["leaves"],by_skill),attempts,mu)
            cues=counts("E:cues:",evidence(x["cues"],by_cue),attempts,mu)
            op_id=by_op.get(x["math"]["op"],[]) if x["math"] else []
            cues.update(counts("E:op:",op_id,attempts,mu))
            yield x,[static(x),prior,leaf,relation(x),cues]
        recent.append((batch[0]["t"],sum(e["y"] for e in batch)/len(batch)))
        for x in batch:
            j=x["j"]
            attempts[j]=x["y"]
            wins+=x["y"]
            for key in x["leaves"]:by_skill[key].append(j)
            for key in x["cues"]:by_cue[key].append(j)
            if x["math"]:by_op[x["math"]["op"]].append(j)

def teacher(p,passed):
    cur=p["cur"]
    batches=list(first(p["h"]))
    used=[x for batch in batches for x in batch]
    end=[x for batch in batches[-3:] for x in batch]
    rel=[x for x in used if set(x["leaves"])&set(cur["leaves"])]
    op=[x for x in used if x["math"] and cur["math"] and x["math"]["op"]==cur["math"]["op"]]
    def fact(a):
        return f'{len(a)}次中答对{sum(i["y"] for i in a)}次'
    text=[]
    if passed["B"] and used:
        text.append(f"只取各题型模板最早一批作答，历史{fact(used)}，其中最近{min(3,len(batches))}批{fact(end)}。")
        if passed["C"] and rel:
            text.append(f"与本题末级知识点有交集的作答{fact(rel)}。")
            if passed["D"] and passed["E"] and op:
                text.append(f"与本题数量关系编码相同的作答{fact(op)}。")
        text.append("仅供把握提示详略。不要复述统计、编号，或推断学生当时用了哪一步。")
    return dict(sample_id=p["sample_id"],teacher_text="".join(text)),dict(
        u=p["u"],cutoff=cur["t"],**{k:[x["j"] for x in a] for k,a in
            dict(all=used,recent=end,leaf=rel,operation=op).items()})
