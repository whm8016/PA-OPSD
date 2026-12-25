"""Bind the historical, pre-reviewed draft probe and the live training protocol."""
from . import (R,SRC,DESIGN,PREV,P,BASE,DK,PANEL,ARMS,REVIEW_CAP,JUDGE_CAP,card,header,qid,
               read,dump,sha,lines,rows)
from ..expert21 import material,prompt,encode,engine,REF
from ..expert21.token_audit import AUDIT,PACK,JOBS
from ..tutor_loss20.panel import dry
from ..tutor_loss20.grade import CFG
from collections import Counter
import shutil

H=DESIGN/'replay03'
NOTE="\n本次备课核对（仅在下一步运用，不提审阅）\n"
GENERIC="先看本题条件，核对数量关系和历史记录是否支持你的表述，再给学生一个具体的下一步。"
BAD={4:1101,11:4144,13:3816,24:4144,35:686,37:4144,38:2269,64:1121,66:1363,79:2196,89:2286,112:2196,114:1104}
UNKNOWN={21:2270,23:1124,26:1108,34:231,59:1364,80:4142,102:1124,123:2678}
SPECIFIC={
    10:("current","本次牛牛家的路线题作答错误，不能把它当作做对的历史来表扬。"),
    14:("history","所给旧题不支持做过这道菱形面积题的断言，只能陈述有记录的经历。"),
    31:("math","去掉多出来的鸡蛋后，得到的是蛋妹所买数量的两倍，须分清剩余量与原总量。"),
    44:("math","内角和包含顶角，先扣掉已知顶角，余下的角度再平分给两个底角。"),
    57:("history","历史只记了整题的结果，无法据此确定学习者分别算过哪些边。"),
    63:("style","这道旧题确实做对过，可以自然地说出题目的共同条件，避免向学生展示内部编号。"),
    71:("math","选四个不同数字等价于去掉其中一个。去掉零也要考虑，四位数首位仍须非零。"),
    77:("math","相同袋子与两个不同的人有区别，给不同的人分糖要考虑谁拿到哪一份。"),
    78:("history","没有记录能确认做对过当前这道鸡圈题，不能用其他图形的作答替代。"),
    85:("image","图未提供，无法确定辅助线是否为高。由所给文字不能断定这条线无关。"),
    91:("image","两种边长都能整除已知面积。先看垂线段对应哪条底，不能靠整除性作选择。"),
    110:("image","没有图中的行列提示数，不能假定一行里有多少个帐篷。"),
    113:("math","旧题要先确定最小除数，本题除数已知，适用的除法关系相同但条件有别。"),
    124:("math","余数应与商和除数的乘积相加才得到被除数，注意把商算进去。"),
    125:("math","被除数内已经含一次余数，四个数相加时还要另加商和余数，逐项检查常数项。")
}
# Supplemental directed minimal pairs. Only the changed fragment is scored.
LOCAL={44:("剩下的180°","剩下的100°"),125:("除数 + 16 =","除数 + 20 ="),
       124:("比除数多出7","比9个除数多出7"),31:("这两部分一共是多少","蛋妹买的数量的两倍是多少"),
       71:("和为3、6、9、12、15","和为12、21"),113:("是一模一样的哦","用到的等式相同、已知条件却不同")}

def note(i,x,t):
    hist={int(v.splitlines()[0].strip("[]")):v[-2:] for v in card(x)["可引用历史"]}
    if i in BAD:
        k=BAD[i]
        assert hist[k]=="错误" and f"[{k}]" in t["segment"]
        return "wrong_result",f"旧题 {k} 的记录是错误，不能说答对了，也不能认定已掌握解法。"
    if i in UNKNOWN:
        k=UNKNOWN[i]
        assert k not in hist and f"[{k}]" in t["segment"]
        return "unsupported", "这次想引用的旧题在可见记录中找不到，只能依据实际列出的题目及结果回顾。"
    return SPECIFIC[i]

def with_note(messages, text):
    m=[dict(x) for x in messages]
    m[-1]["content"]+=NOTE+text
    return m

def first_difference(old,new):
    return next((j for j,(a,b) in enumerate(zip(old,new)) if a!=b),None)

def probe_rows():
    panel=material()
    assert sha(H/"summary.json")=="ca617e8d8a1d3700deb77f3fa5c6dc94e94fe4369a82057dee68b806ab933f29"
    assert sha(H/"positions.jsonl")==read(H/"summary.json")["positions_sha"]
    assert all(sha(k)==h for k,h in read(H/"inputs.json").items())
    data=[]
    source=zip(rows(P/"fit.jsonl"),panel,rows(H/"positions.jsonl"),rows(PACK/"first.jsonl"),rows(AUDIT),strict=True)
    for i,(x,(y,d,_,_),t,ref,a) in enumerate(source):
        assert t["i"]==i and x["id"]==y["id"]==d["id"]==t["id"]==ref["id"]==a["id"]
        assert ref["public"]==x["public"] and ref["teacher"]==x["teacher"] and prompt(x["public"])==d["prompt"]
        task=dict(i=i,id=x["id"],question=qid(x),old=d["tokens"],public=x["public"],teacher=x["teacher"],
                  accepted=t["accepted"],status=t["status"],eligible=[],reason=None)
        if t["accepted"]:
            kind,why=note(i,x,t)
            assert t["corrected"] not in why and "<|" not in why
            k=t["first_difference"]
            new=ref["gold"][:t["direct_range"][1]]
            assert k==first_difference(d["tokens"],new)
            # Keep one original replacement segment. Exclude special EOS and later segments.
            end=t["cut"]+len(encode(t["segment"]))
            old=d["tokens"]
            text=d["content"]
            left=engine().decode(old[:t["cut"]],skip_special_tokens=False)
            target=left+t["segment"]
            end=next(j for j in range(k+1,len(old)+1) if engine().decode(old[:j])==target)
            task.update(kind=kind,reason=why,why_sha=sha(AUDIT))
            task["eligible"].append(dict(name="action",k=k,a=new[k:],b=old[k:end],quote=t["match"]))
            if i in LOCAL:
                frm,to=LOCAL[i]
                assert text.count(frm)==1
                start=text.index(frm)
                before=max(j for j in range(len(old)) if text[:start].startswith(engine().decode(old[:j],skip_special_tokens=False)))
                raw=engine().decode(old[:before],skip_special_tokens=False)
                fixed=old[:before]+encode(text[len(raw):start]+to)
                l=first_difference(old,fixed)
                assert l is not None and l>=before
                assert engine().decode(fixed)==text[:start]+to
                task["eligible"].append(dict(name="local",k=l,a=fixed[l:l+1],b=old[l:l+1],old_span=frm,new_span=to))
        data.append(task)
    assert len(data)==128 and sum(z["accepted"] for z in data)==36
    return data

def freeze():
    base=dry()
    data=probe_rows()
    assert len({x["id"] for x in data})==128
    assert [x["id"] for x in data]==base["fit_ids"]==read(PANEL)["fit"]
    assert set(ARMS)=={"ce","mix","kl"} and REVIEW_CAP+JUDGE_CAP==916<=1000
    plan=dict(parent=BASE,revision=base["revision"],fit=base["fit_ids"],dev=base["dev_ids"],seed=42,lr=5e-5,steps=32,batch=4,
        sampling=base["fit_sampling"],deployment=base["deployment"],source=base["input"],card_counts=[sum(len(card(x)["可引用历史"]) for x in rows(P/f)) for f in ["fit.jsonl","dev.jsonl"]],
        control=sha(DK/"demo.jsonl"),panel=sha(PANEL),decisions=sha(H/"positions.jsonl"),why=sha(SRC/"panel.py"),
        arms=ARMS,official=CFG,review_cap=REVIEW_CAP,judge_cap=JUDGE_CAP,review_retries=40,judge_retries=60,
        protocol=sha(R/"约定.md"),design=sha(DESIGN/"设计.md"),sealed=False,training_pool=420,
        categories=dict(Counter(x.get("kind","no_edit") for x in data)))
    lines(R/"probe.jsonl",data)
    plan["probe"]=sha(R/"probe.jsonl")
    dump(R/"plan.json",plan)
    print("plan",plan["categories"],plan["card_counts"],sha(R/"plan.json"))

def get_plan():
    v=read(R/"plan.json")
    assert v["protocol"]==sha(R/"约定.md") and v["probe"]==sha(R/"probe.jsonl")
    assert v["why"]==sha(SRC/"panel.py") and v["parent"]==BASE and all(sha(P/k)==h for k,h in v["source"].items())
    assert v["fit"]==read(PANEL)["fit"] and v["control"]==sha(DK/"demo.jsonl") and v["panel"]==sha(PANEL)
    return v

def common(job):
    get_plan()
    p=job/"payload"
    p.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(P/"code.zip",p/"code.zip")
    return p

def bind(p,**kw):
    for f in p.glob("*.py"):compile(f.read_text("utf8"),f.name,"exec")
    d=dict(parent=BASE,plan=sha(R/"plan.json"),sha={q.name:sha(q) for q in p.iterdir()},**kw)
    dump(p/"bind.json",d)
    return d

if __name__=="__main__":
    freeze()
