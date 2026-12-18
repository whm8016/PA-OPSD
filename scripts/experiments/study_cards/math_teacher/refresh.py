"""Feedback from the four-person pilot. The other 19 were not used to derive either rule."""
from collections import Counter
from tokenizers import Tokenizer
from . import ROOT, PRIOR
from .prepare import pin
from ...tutor_repair.task import read, rows, write, add, digest, split
from ..math_state.panel import TOKENIZER, encode

REVISED = ("repeat","unrelated","checked","personal","switched")
SOURCE = ("own","own","role","own","swap")
OPERATOR = """检查减法中的数量。只有一个数扩大或缩小，不能说差也按相同倍数变化。比如80−15和800−15，前者的差乘十不等于后者。回顾旧题只说谁添零或谁写错，不要补写旧题结果的倍数。"""
TARGET = """检查人数中的对象。用女生人数的两倍减几得到的是男生人数，不能再把这个式子和男生人数相加当作总人数。回顾旧题只说条件或所求，不能把列式当作学生实际写下的内容。"""
SHARED = """把检查留在备课中。第一句只复述旧题条件，不作引申。不输出示例答案、验算过程或学生做法。有第二句任务时就照该任务提一个问题，不再另加步骤。"""


def check(pilot):
    drafts={x["num"]:x["draft"] for x in rows(pin(ROOT/pilot,"paper.jsonl"))}
    assert len(drafts)==20 and "27 + 2x - 3" in drafts[14]
    assert all("差就变成了原来的10倍" in drafts[i] for i in (1,5,10,11,17,20))
    assert all("当时你" in drafts[i] for i in (9,14,18))
    proofs=read(pin(PRIOR/"freeze01","anchor_certificates.json"))
    a,b=proofs["3816"]["audit_only"]
    m,f,total=proofs["3261"]["audit_only"]
    assert a-b==90 and 10*a-b==3240 and 10*(a-b)!=3240
    assert 10*a-b-10*(a-b)==9*b
    assert 10*80-15!=10*(80-15) and 10*80-0==10*(80-0)
    assert m==2*f-3 and m+f==total!=m+2*f-3
    return dict(operator_sources=[1,5,10,11,17,20],count_sources=[9,14,18],
                old_difference=a-b,wrong_difference=10*a-b,nonscaling_confirmed=True,
                zero_subtrahend_counterexample=True,roles_disjoint=True)


def run(out, panel, pilot):
    original=read(pin(ROOT/panel,"manifest.json"))
    assert original["plan"]==digest(ROOT/"预案.md")
    checked=check(pilot)
    write(out/"critic.json",dict(**checked,operator=OPERATOR,target=TARGET,shared=SHARED,
         pilot=digest(ROOT/pilot/"paper.jsonl"),notes=digest(ROOT/"试读20.tsv")))
    cases=rows(pin(ROOT/panel,"rows.jsonl"))
    lookup={r["i"]:r for r in cases}
    for r in cases:
        add(out/"rows.jsonl",r)
    tok=Tokenizer.from_file(str(TOKENIZER))
    stats={}
    for part,n in (("pilot",20),("rest",210)):
        tasks=rows(pin(ROOT/panel,part+".jsonl"))
        assert len(tasks)==n
        lengths=[]
        for j in range(0,n,5):
            old={x["arm"]:x for x in tasks[j:j+5]}
            assert len(old)==5 and len({(x["i"],x["order"]) for x in old.values()})==1
            info=lookup[old["raw"]["i"]]
            pos,neg=(OPERATOR,TARGET) if info["q"]=="3817" else (TARGET,OPERATOR)
            byarm={}
            for arm,source in zip(REVISED,SOURCE,strict=True):
                sample=old[source]
                msg=[dict(x) for x in sample["public"]]
                if arm!="repeat":
                    msg[1]["content"]+="\n上一轮复核经验（不向学生复述）\n"+(neg if arm=="unrelated" else pos)+"\n"+SHARED
                assert split({"public":msg})[:2]==split(old["raw"])[:2]
                assert msg[0]==old["raw"]["public"][0]
                ids=encode(tok,msg)
                assert len(ids)<2048 and (ids==sample["prompt"])==(arm=="repeat")
                t=dict(sample,public=msg,prompt=ids,arm=arm)
                byarm[arm]=t
                add(out/(part+".jsonl"),t)
                lengths.append(len(ids))
            assert byarm["unrelated"]["public"][1]["content"].replace(neg,pos)==byarm["personal"]["public"][1]["content"]
            assert info["changed"]==(byarm["personal"]["prompt"]!=byarm["switched"]["prompt"])
        stats[part]=dict(n=n,min=min(lengths),max=max(lengths))
    manifest=dict(original,arms=list(REVISED),sizes=stats,prior=digest(ROOT/panel/"manifest.json"),
       source=digest(out/"critic.json"),worker=digest(out/"code"/"refresh.py"),feedback=digest(ROOT/"第一轮后经验方案.md"),
       files={f.name:digest(f) for f in out.glob("*.jsonl")})
    write(out/"manifest.json",manifest)
    print(checked,stats)
