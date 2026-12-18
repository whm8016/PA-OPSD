"""Independently enumerate the best shared anchor per prompt and audit the shortlist."""
from collections import Counter,defaultdict
from itertools import combinations
from .ship import pin
from ..math_state.common import public, checked, stem, template
from ..math_state.panel import origins
from ...diagnoser_evidence.evidence import fields
from ...tutor_repair.task import read,rows,write,add,digest,split,H,q

# Post hoc, one reader, only a shortlist of mathematical bridges. Unlisted items need a diagram
# or have no sufficiently specific bridge for this screen. No generated response is scored here.
BRIDGE={
 ("2679","2293"):("same","商无余数且已知两数和。由商写成倍数关系，旧题求被除数，本题求除数。"),
 ("2679","2290"):("step","用除数、商、余数表示被除数。旧题有余数，本题余数为零，还需要合计。"),
 ("2679","1337"):("step","先更新人数总和，再按二比一分份。本题省去人数进出，商为五。"),
 ("2679","1339"):("step","内部倒油后合计不变，再由三比一分份。本题只需把整除转成份数。"),
 ("2679","1095"):("step","拿走一部分后按二比一分份。本题已给可直接分份的总和。"),
 ("1522","167"):("step","同一段时间内的路程差等于速度差乘时间。本题必须先从相遇总路程恢复未知速度。"),
 ("1522","692"):("step","两车合计路程等于速度和乘时间。折返首次相遇的合计是全程两倍，当前为一倍。"),
 ("3642","641"):("distant","同一总数有两种一次表达式，可以令其相等。旧题带图，当前要翻译比几倍少几。"),
 ("3642","1487"):("distant","总数写成两种一次表达式，注意增加一倍改变系数。仅为方程形式相似。"),
 ("3642","1489"):("distant","以同一个未知数表达两个相等总数。旧题需先扣出猴王，仅为方程形式相似。"),
 ("1031","1141"):("distant","用一个量表达另一个量。倍数带偏移和恰是整数倍有差别，已知差和已知和也不同。"),
 ("1031","1142"):("distant","都要区分变化前后，但书架的倍数关系在变化后，年龄的倍数关系在变化前。"),
 ("1031","1177"):("distant","用一个量表达倍数关系。旧题给差且倍数有偏移，不能照搬。")}


def verify_pairs(groups,candidates,condition):
    # Check against all pairs. No graph optimizer is needed in an exact group, because
    # the feasible edges for each (current,old,prediction) are complete bipartite.
    graph=defaultdict(set)
    for cur,students in groups.items():
        for a,b in combinations(students,2):
            if condition=="same_prediction" and a["prediction"]!=b["prediction"]:
                continue
            for h in a["old"].keys() & b["old"].keys():
                x,y=a["old"][h],b["old"][h]
                if condition!="wide" and not (x["eligible"] and y["eligible"]):continue
                if x["ok"]==y["ok"]:continue
                cls=a["prediction"] if condition=="same_prediction" else "*"
                u,v=(b,a) if x["ok"] else (a,b)
                graph[cur,h,cls].add((u["i"],v["i"]))
    counts=Counter()
    for (cur,h,cls),edges in graph.items():
        n,len_pos=len({x for x,y in edges}),len({y for x,y in edges})
        assert len(edges)==n*len_pos
        counts[cur,h]+=min(n,len_pos)
    used=set()
    found={}
    for item in candidates:
        cur=item["q"]
        order=[]
        for choice in item["choices"]:
            h=choice["h"]
            matched=set()
            for v in choice["pairs"]:
                assert (v["no"],v["yes"]) in graph[cur,h,v["prediction"]]
                matched.update([v["no"],v["yes"]])
            assert len(matched)==2*choice["n"]==len(choice["pairs"])*2
            assert (cur,h) not in found
            found[cur,h]=choice["n"]
            order.append((-choice["n"],int(h)))
            if len(order)==1:
                assert not used&matched
                used.update(matched)
        assert order==sorted(order)
    assert found==counts
    return len(used)//2


def run(out,source):
    panel=rows(pin("quote_panel02","rows.jsonl"))
    previous=read(pin(source,"inputs.json"))
    records=rows(pin(source,"history.jsonl"))
    candidates=rows(pin(source,"candidates.jsonl"))
    summary=read(pin(source,"checks.json"))
    raw=public()
    parents,trained=origins(raw)
    items={v["q"]:v["body"] for v in rows(checked("inventory01","items.jsonl"))}
    def mark(k):
        return template(items[k].partition(r"\square\div")[0])
    known={r["id"] for r in panel}
    small={r["q"] for r in panel}|{k for r in panel for k in r["results"]}
    seen=set()
    for s in parents.values():
        if s["i"] in trained:
            current,card,_=split(s)
            seen.add(q(current))
            seen.update(q(x) for x in card[H])
    assert previous["exposure"]==dict(adapted=sorted(seen),panel=sorted(small))
    checked_modes={}
    for mode in ("live3","fresh"):
        table={z["i"]:z for z in records if z["mode"]==mode}
        held=small|seen if mode=="live3" else small
        prior={mark(k) for k in held}
        everyone=defaultdict(list)
        for i,(packet,c,history) in enumerate(raw,1):
            parent=parents[packet["sample_id"]]
            if packet["sample_id"] in known or (mode=="live3" and parent["i"] in trained):continue
            now=fields(c)
            cur=now["qid"]
            if mark(cur) in prior:continue
            r=table[i]
            assert cur==r["q"] and r["prediction"]==parent["prediction"]
            old={}
            for j,s in enumerate(history,1):
                v=fields(s)
                k=v["qid"]
                if v["date"]>=now["date"] or k==cur:continue
                assert v["result"] in ("正确","错误")
                common=bool(set(v["concepts"]).intersection(now["concepts"]))
                eligible=common and mark(k)!=mark(cur) and mark(k) not in prior
                old[k]=dict(q=k,ok=int(v["result"]=="正确"),pos=j,common=common,eligible=eligible)
            assert old=={t["q"]:t for t in r["old"]}
            everyone[cur].append(dict(i=i,old=old,prediction=r["prediction"]))
        assert sum(map(len,everyone.values()))==len(table)==summary["mode"][mode]["by_template"]
        counts={}
        for condition,ref in summary["mode"][mode]["stats"].items():
            check=[t for t in candidates if (t["mode"],t["condition"])==(mode,condition)]
            counts[condition]=verify_pairs(everyone,check,condition)
            assert counts[condition]==ref["pairs"] and len(check)==ref["items"]
        checked_modes[mode]=counts
    selected=[r for r in candidates if (r["mode"],r["condition"])==("live3","same_prediction")]
    review={}
    for r in selected:
        cur=r["q"]
        for a in r["choices"]:
            h=a["h"]
            fallback=("diagram","至少一道题依赖图示，不从文本推断。") if "[图]" in items[cur]+items[h] else ("skip","本次未找出足以决定追问的具体共用步骤。")
            cat,reason=BRIDGE.get((cur,h),fallback)
            review[cur,h]=cat
            add(out/"samples.jsonl",dict(q=cur,h=h,current=items[cur],old=items[h],
                                    grade=cat,reason=reason,pairs=a["pairs"]))
    assert set(BRIDGE)<=set(review) and len(review)==69
    examples={}
    for i in [270,300,58,106]:
        p,c,hist=raw[i-1]
        now=fields(c)
        cutoff=now["date"]
        assert now["qid"]==("2679" if i in (270,300) else "1522")
        relevant=[]
        for pos,raw_v in enumerate(hist,1):
            v=fields(raw_v)
            if v["qid"] not in ("1337","1339","2290","2293","2294","2295","2288","167","692"):continue
            relevant.append(dict(pos=pos,q=v["qid"],date=v["date"].isoformat(),before=v["date"]<cutoff,ok=int(v["result"]=="正确")))
        examples[i]=dict(current=now["qid"],time=cutoff.isoformat(),prediction=parents[p["sample_id"]]["prediction"],
                         matched=[t for t in relevant if t["before"]],excluded=sum(1 for s in hist if fields(s)["date"]>=cutoff))
    for i,a in examples.items():
        assert a["prediction"]=="Procedural Error"
        before={t["q"]:t for t in a["matched"]}
        if i in (270,300):
            assert [before[q0]["ok"] for q0 in ("1337","1339","2290","2293","2294","2295")]==([1,1,0,0,1,1] if i==270 else [0,0,1,1,1,0])
            assert before["2293"]["date"]==before["2294"]["date"]
        else:assert before["167"]["ok"]==int(i==106)
    write(out/"cases.json",examples)
    report=dict(source=digest(pin(source,"checks.json")),n=420,api=0,steps=0,review=Counter(review.values()),
                modes=checked_modes,anchors=len(review),trained=len(trained),previous_items=len(seen),panel_items=len(small))
    write(out/"checks.json",report)
    print(report)
