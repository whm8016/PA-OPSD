"""Prepare identical visible evidence; four conditions, two presentation orders, no answers."""
from collections import Counter,defaultdict
import json
import re
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer
from .common import public, data, root, lines,dump,packet,checked, BASE
from .state import event,valid,statistics
from ...tutor_repair.task import split,facts,H
from .equations import certify

LINEAGE=root/"tutor_lineage_20261216_r1"
CHECKPOINT=LINEAGE/"weights01/live3/adapter_model.safetensors"
ROUTER=root/"router_content_opd_20261212_r2/packet"
TOKENIZER=Path("data/models/qwen2.5-7b-instruct-a09a354/tokenizer.json")
START_SHA="fe59a5ec2d40608ff06d9c10a81a6104cacdacaadb8816e227f29c0d12a731a2"
ARMS=("raw","math","own","swap")
FIRST=(45,154,66,176)
MATCH={"3261":("768","2189","770"),"3817":("3812","3813","3814","3815","3816")}
MATH={
    "3261":"男生人数已知。少三人是相对女生人数的两倍而言，女生人数是中间量，最后问全班。注意区分多几与少几，不能照搬旧题的符号。",
    "3817":"被减数没有变，变的是减数。减数个位漏零会变小，算出的差反而变大。被减数末尾添零是另一种变化，不能直接套用。"
}
ADVICE={
    "goal":"先请学生比较只求女生和求全班的区别，问求出女生后还要做什么。",
    "inverse":"先请学生说出男生比女生的两倍少三人时，要怎样从男生人数还原女生的两倍。",
    "roles":"先请学生指出题中谁是已知量、谁被取两倍，可以先用一句话说清关系。",
    "compare":"请先比较两种竖式的变化，问漏零的量是谁，原来不变的那个数是谁。",
    "example":"先用一道简单的两位数减数作例子，请学生写出它漏掉个位零后会变成几。",
    "effect":"请学生先判断减数变小而被减数不变时，差会怎么变，再检查题里两个差的方向。",
    "identify":"先让学生在一个简单减法算式中认清减号前后的名称，再指认哪一项发生了变化。"
}
COMMON="结合一条有依据的旧题事实，向学生提出一个现在就能做的数学问题。不要推断他以前用过什么方法或这次错在哪里。"
def advice(q,records):
    y={v.q:v.ok for v in records}
    if q=="3261":
        assert "770" in y and "2189" in y
        if y["770"]:return "goal"
        return "inverse" if y["2189"] else "roles"
    if "3816" not in y:return "identify"
    if y["3816"]:return "compare"
    if not sum(y.values()):return "identify"
    return "effect" if y.get("3814") else "example"

def encode(tok,chat):
    text="".join("<|im_start|>"+r["role"]+"\n"+r["content"]+"<|im_end|>\n" for r in chat)
    return tok.encode(text+"<|im_start|>assistant\n",add_special_tokens=False).ids

def origins(samples):
    manifest=data.read_json(ROUTER/"manifest.json")
    assert data.digest(ROUTER/"train.jsonl")==manifest["hashes"]["train"]
    assert data.digest(ROUTER/"folds.json")==manifest["folds"]
    folds=data.read_json(ROUTER/"folds.json")
    # The legacy packet also contains 140 second-stage predictions at its end.
    base=data.read_jsonl(ROUTER/"train.jsonl")[:420]
    assert folds["ids"]==[p["sample_id"] for p,c,h in samples]==[z["id"] for z in base]
    qids=[event(c,200,True).q for p,c,h in samples]
    assert sorted(i for f in folds["folds"] for i in f["held"])==list(range(420))
    for f in folds["folds"]:
        assert sorted(f["held"]+f["fit"])==list(range(420))
        assert not {qids[i] for i in f["held"]}&{qids[i] for i in f["fit"]}
    path=LINEAGE/"panel01/train.jsonl"
    assert data.digest(path)==data.read_json(path.with_name("manifest.json"))["files"]["train.jsonl"]
    parent={r["id"]:r for r in data.read_jsonl(path)}
    assert len(parent)==420 and all(parent[r["id"]]["prediction"]==r["prediction"] for r in base)
    trained={x["i"] for j in (1,2,3) for x in data.read_json(LINEAGE/f"fit01/result/live{j}_examples.json")}
    return parent,trained

def assign(panel):
    donors={}
    for q in MATCH:
        group=[x for x in panel if x["q"]==q]
        costs=[[1000 if x["i"]==y["i"] else int(x["advice"]==y["advice"]) for y in group] for x in group]
        i,j=linear_sum_assignment(costs)
        for a,b in zip(i,j,strict=True):
            assert a!=b
            donors[group[a]["i"]]=group[b]
    assert sorted(donors)==sorted(v["i"] for v in donors.values())
    return donors

def run(out,freeze):
    lock=data.read_json(checked(freeze,"lock.json"))
    for m,k in lock["codes"].items():assert data.digest(out/"code"/(m+".py"))==k
    assert data.digest(CHECKPOINT)==START_SHA
    samples=public()
    parent,trained=origins(samples)
    tok=Tokenizer.from_file(str(TOKENIZER))
    panel=[]
    for i,(p,c,h) in enumerate(samples,1):
        now=event(c,200,True)
        if now.q not in MATCH:continue
        assert certify(now.body)
        z=parent[p["sample_id"]]
        assert encode(tok,z["public"])==z["prompt"] and split(z)[0]==c
        old=valid(now,[event(t,j) for j,t in enumerate(h,1)])
        last={v.q:v for v in old}
        visible=sorted([last[q] for q in MATCH[now.q] if q in last],key=lambda v:v.pos)
        a=advice(now.q,visible)
        hist=statistics(now,old)
        base={"相关作答数":hist[3],"正确数":hist[4],"距最近相关作答天数":hist[6]}
        panel.append(dict(i=i,id=z["id"],parent_i=z["i"],live3_update=z["i"] in trained,
             q=now.q,prediction=z["prediction"],source=c,visible=[v.raw for v in visible],positions=[v.pos for v in visible],
             results={v.q:v.ok for v in visible},advice=a,base=base))
    assert Counter(x["q"] for x in panel)=={"3261":7,"3817":16}
    assert [x["i"] for x in panel if x["q"]=="3817" and "3816" not in x["results"]]==[91]
    donors=assign(panel)
    tasks=[]
    for r in panel:
        donor=donors[r["i"]]
        r.update(donor=donor["i"],swap=donor["advice"],changed=r["advice"]!=donor["advice"])
        for order in ("forward","reverse"):
            visible=r["visible"] if order=="forward" else r["visible"][::-1]
            for arm in ARMS:
                card=dict(r["base"],**{H:visible})
                if arm!="raw":card["数学关系"]=MATH[r["q"]]
                if arm in ("own","swap"):card["备课建议"]=ADVICE[r["advice" if arm=="own" else "swap"]]
                msg=packet.messages(r["source"],dict(prediction=r["prediction"],card=card))
                assert msg[0]==parent[r["id"]]["public"][0]
                msg[1]["content"]+="\n"+COMMON
                t=dict(id=r["id"],i=r["i"],arm=arm,order=order,prediction=r["prediction"],public=msg,prompt=encode(tok,msg))
                cur,actual,tail=split(t)
                assert cur==r["source"] and actual==card and tail.splitlines()[0]==r["prediction"]
                assert tail.splitlines()[:2]==split(parent[r["id"]])[2].splitlines()[:2]
                assert len(t["prompt"])<2048 and facts(t)[0]==r["q"]
                tasks.append(t)
    assert len(tasks)==184
    lengths=[len(t["prompt"]) for t in tasks]
    lines(out/"samples.jsonl",panel)
    lines(out/"tasks.jsonl",tasks)
    lines(out/"pilot.jsonl",[t for t in tasks if t["i"] in FIRST and t["order"]=="forward"])
    lines(out/"rest.jsonl",[t for t in tasks if t["i"] not in FIRST or t["order"]=="reverse"])
    info=dict(parent=START_SHA,tok=data.digest(TOKENIZER),router=data.digest(ROUTER/"train.jsonl"),
        lineage=data.digest(LINEAGE/"panel01/train.jsonl"),rubric=data.digest(BASE/"第一问约定.md"),api=0,steps=0,
        records=len(panel),prompts=len(tasks),length_range=[min(lengths),max(lengths)],pilot=FIRST,
        changed=sum(r["changed"] for r in panel),live3=[r["i"] for r in panel if r["live3_update"]],
        advice=Counter(r["advice"] for r in panel),diagnosis=Counter(r["prediction"] for r in panel),
        files={x.name:data.digest(x) for x in out.glob("*.jsonl")})
    dump(out/"binding.json",info)
    print(info)
