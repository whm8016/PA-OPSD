"""Matched third probe. All numerical quotes are prefix spans from the learner's history."""
from collections import Counter
from scipy.optimize import linear_sum_assignment
from tokenizers import Tokenizer
from . import ROOT,PRIOR
from .prepare import pin,GUARD,LINK,ACTIONS,messages
from ..math_state.common import public,packet,TRAIN_HASH,stem
from ..math_state.state import event,valid,statistics
from ..math_state.panel import origins,COMMON,CHECKPOINT,START_SHA,TOKENIZER,encode
from ...tutor_repair.task import split,facts,write,rows,read,add,digest,H
ARMS=("raw","focus","quote","guided","donor")
PILOT=(45,66,99,187)
PAIRS={
  "1101":("1104","2277","1102","2276"),"1102":("2277","1104","2276"),
  "1120":("2423","2422"),"1125":("2426","2425","1121"),
  "2288":("2424","2426","2425","1121"),"2291":("2286","2285","2678")}
NUM={"1101":8,"1102":3,"1120":8,"1125":6,"2288":6,"2291":4,"3261":7,"3817":16}
# End of the condition span, without an answer, question, solved value or student attribution.
END={"770":"少5人","3815":"是201","3816":"是3240","1104":"4倍","2277":"3倍",
     "2423":"是48","2426":"余数是6","2424":"是2408","2286":"有余数"}
MATH={**LINK,
   "1104":"选[1104]。旧题拿走的是一些乒乓球，拿走后两种球的总数改变。当前是小青把一部分巧克力给大朋，要区分对内转送和从外部拿走。倍数关系描述的是动作之后。",
   "2277":"选[2277]。旧题是甲给乙一些巧克力，当前题是姐姐给妹妹一些发卡。送出者少了，接收者多了。旧题给的是变化后的倍数，当前给的是变化后的相差量。",
   "2423":"选[2423]。旧题恰能整除，给的是被除数和除数之和。本题有余数，给的是四数之和。注意算式中哪些量计入了这个和。",
   "2426":"选[2426]。旧题能用除数、商、余数表示被除数。当前也是有余数的除法，但被除数和除数同时放大。别把商和余数当成同一个量。",
   "2424":"选[2424]。两题给了商、余数以及被除数和除数的和。商相同，余数与总和不同。需要重新列本题的式子。",
   "2286":"选[2286]。两题都已知商和除数，问有余数时被除数的最大值。余数的范围取决于各自的除数。"}
CODE={"1101":("give","conserve"),"1102":("give","gap"),"1120":("parts","omit"),
      "1125":("law","scale"),"2288":("law","replace"),"2291":("bound","maxrem")}
TASKS={**ACTIONS,
       "give":"只请学生从题中认清谁给了谁，哪一方变少、哪一方变多。",
       "conserve":"只问转送后两人的巧克力总数有没有改变。",
       "gap":"只问送完之后两人的差距比原来大了还是小了。",
       "parts":"只请学生一一说出题目中的总和由哪四个量组成。",
       "omit":"只请学生指出想得到前两个数的和，需要从四数之和中去掉哪两项。",
       "law":"只请学生写出用除数、商、余数表示被除数的通用关系式，先不用代数值。",
       "scale":"只让学生把原来的带余除法等式两边同乘题中倍数，问右边哪几项要随之乘。",
       "replace":"只请学生设除数为一个字母，写出用它表示本题被除数的式子。",
       "bound":"只请学生说出余数和除数之间必须满足什么大小关系。",
       "maxrem":"只问本题允许的最大余数是多少。"}

def excerpt(v):
    end=END[v.q]
    assert v.body.count(end)==1 and stem(v.raw)==v.body
    text=v.body[:v.body.index(end)+len(end)].replace(",","，").replace(".","，")
    assert text and not any(x in text for x in ("结果:","知识点","$","[","？","?"))
    return f"旧题[{v.q}]里，{text}。"


def change(group):
    mat=[[1_000 if x["i"]==y["i"] else int(x["own"]==y["own"]) for y in group] for x in group]
    a,b=linear_sum_assignment(mat)
    for j,k in zip(a,b,strict=True):
        assert j!=k
        s,r=group[j],group[k]
        s.update(swap=r["own"],donor=r["i"],changed=s["own"]!=r["own"])


def make(out):
    previous={r["i"]:r for r in rows(pin(PRIOR/"panel02","samples.jsonl"))}
    prev={r["i"]:r for r in rows(pin(ROOT/"panel01","rows.jsonl"))}
    samples=public()
    parents,trained=origins(samples)
    panel=[]
    for i,(p,c,h) in enumerate(samples,1):
        now=event(c,200,True)
        q=now.q
        if q not in NUM:continue
        old=valid(now,[event(t,j) for j,t in enumerate(h,1)])
        recent={x.q:x for x in old}
        if i in prev:
            source=previous[i]
            visible=[recent[k] for k in source["results"]]
            assert [t.raw for t in visible]==source["visible"]
            features=prev[i]
            anchor=features["anchor"]
        else:
            anchor=PAIRS[q][0]
            if anchor not in recent:
                add(out/"missing.jsonl",dict(i=i,q=q,reason="no strict anchor",anchor=anchor))
                continue
            visible=sorted((recent[k] for k in PAIRS[q] if k in recent),key=lambda t:t.pos)
            features=dict(i=i,q=q,anchor=anchor,own=CODE[q][recent[anchor].ok],
                          results={v.q:v.ok for v in visible})
        assert valid(now,visible)==visible and anchor in features["results"]
        v=recent[anchor]
        parent=parents[p["sample_id"]]
        assert split(parent)[0]==c
        hist=statistics(now,old)
        base={"相关作答数":hist[3],"正确数":hist[4],"距最近相关作答天数":hist[6]}
        r=dict(features,live3=parent["i"] in trained,id=p["sample_id"],prediction=parent["prediction"],
               source=c,visible=[t.raw for t in visible],positions=[t.pos for t in visible],
               excerpt=excerpt(v),base=base,group="first" if i in prev else "new",reversible=len(visible)>1)
        if i in prev:
            assert r["live3"]==prev[i]["live3"] and r["base"]==source["base"]
        panel.append(r)
    assert Counter(r["q"] for r in panel)==NUM
    for q in PAIRS:
        change([r for r in panel if r["q"]==q])
    assert sorted(r["donor"] for r in panel)==[r["i"] for r in panel]
    return panel


def message(base,r,arm):
    assert arm in ARMS
    public=[dict(x) for x in base]
    if arm!="raw":
        public[1]["content"]+="\n"+GUARD+"\n数学联系（只供备课）\n"+MATH[r["anchor"]]
    if arm in ("quote","guided","donor"):
        public[1]["content"]+="\n核过的旧题条件。首句逐字使用这一句，保留原来的数值，不作引申。\n"+r["excerpt"]
    if arm in ("guided","donor"):
        public[1]["content"]+="\n第二句的任务（只供备课）\n"+TASKS[r["own" if arm=="guided" else "swap"]]
    return public


def run(out):
    panel=make(out)
    assert START_SHA==digest(CHECKPOINT)
    tok=Tokenizer.from_file(str(TOKENIZER))
    orig={(t["i"],t["order"],t["arm"]):t for part in ("pilot","rest")
          for t in rows(pin(ROOT/"panel01",part+".jsonl"))}
    for r in panel:
        add(out/"rows.jsonl",r)
        for order in ("forward","reverse"):
            card=dict(r["base"],**{H:r["visible"] if order=="forward" else r["visible"][::-1]})
            base=packet.messages(r["source"],dict(prediction=r["prediction"],card=card))
            base[1]["content"]+="\n"+COMMON
            byarm={}
            for arm in ARMS:
                msg=message(base,r,arm)
                ids=encode(tok,msg)
                assert len(ids)<2048 and r["id"] not in str(msg)
                task=dict(i=r["i"],order=order,arm=arm,prediction=r["prediction"],public=msg,prompt=ids)
                if r["group"]=="first" and arm in ("raw","focus"):
                    ref=orig[r["i"],order,"role" if arm=="focus" else arm]
                    assert ref["prompt"]==ids and ref["public"]==msg
                assert split(task)[:2]==(r["source"],card) and split(task)[2].splitlines()[0]==r["prediction"]
                q,yes,no=facts(task)
                assert r["q"]==q and r["results"]==dict.fromkeys(yes,1)|dict.fromkeys(no,0)
                part="pilot" if r["i"] in PILOT and order=="forward" else "rest"
                byarm[arm]=ids
                add(out/(part+".jsonl"),task)
            assert (byarm["guided"]!=byarm["donor"])==r["changed"]
    sizes={}
    for f in ("pilot","rest"):
        seq=rows(out/(f+".jsonl"))
        size=[len(r["prompt"]) for r in seq]
        sizes[f]=dict(n=len(seq),min=min(size),max=max(size))
    assert sizes["pilot"]["n"]==20 and sizes["rest"]["n"]==560
    summary={q:dict(n=NUM[q],live3=sum(r["live3"] for r in panel if r["q"]==q),actions=Counter(r["own"] for r in panel if r["q"]==q),
                    reversible=sum(r["reversible"] for r in panel if r["q"]==q),changed=sum(r["changed"] for r in panel if r["q"]==q)) for q in NUM}
    manifest=dict(n=len(panel),orders=2,arms=ARMS,sizes=sizes,selection=summary,
                base=read(PRIOR/"autodl01/pin.json"),parent=START_SHA,source=TRAIN_HASH,pilot=PILOT,
                plan=digest(ROOT/"预案.md"),quote=digest(ROOT/"旧题摘录预案.md"),worker=digest(out/"code"/"quote.py"),
                files={p.name:digest(p) for p in out.glob("*.jsonl")},api=0,steps=0)
    write(out/"manifest.json",manifest)
    print(sizes,summary)
