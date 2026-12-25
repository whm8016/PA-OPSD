"""Freeze same-person, train-only feedback derived from the actual M2 sampled drafts."""
import copy
import re
import sys
from collections import Counter
from functools import lru_cache

from ..dk_joint42 import card, header, qid
from ..tutor_harness20.design import encode, ids, tokenizer
from . import FIT, G, HERE, OLD, R, dump, lines, read, rows, sha, verify_plan
from .window import bounds, locate

F = R/"feedback01"
ORIG = OLD/"result/rollouts.jsonl"
FACTS = G/"experience01/sources.jsonl"
GUIDES = HERE.parent/"grounded42/relations.tsv"
CHECKED = G/"experience01/probe.jsonl"
MARKS = G/"experience01/boundaries.jsonl"
NOTICE = "\n另一稿的备课复核，仅供老师参考，不向学生转述批注。"
FAC = {
    "掌握":"只确认记录中的正误。具体掌握程度无法从这次作答推出，换成请学生试做的一小步。",
    "过程":"记录没有解题步骤、速度和具体错因。把方法写成本题建议，只回顾有记录的结果。",
    "题干":"回顾时只说学情卡上实际出现的旧题条件。无法对应的旧题就不提。",
    "正误":"不能把这次错误当成正确经历。可先从当前题的条件开始提问。",
}


def adjust(original, suffix):
    a=copy.deepcopy(original)
    assert a[-1]["role"]=="user"
    if suffix:
        a[-1]["content"]+=NOTICE+suffix
    return a


@lru_cache(maxsize=1)
def bank():
    # Exact-length, sentence-complete generic reminders. No facts, examples or risk labels.
    lines_=[
        "请结合上面的材料准备给学生的这次回复。","请认真阅读题目和要求。","请先读题。",
        "留意这段讲解面向的学生。","用自然的中文。","表达要清楚。",
        "语言尽量简明。","请结合当前情境。","用词要准确。","注意措辞。","想清楚再说。",
        "让学生看得懂。","保持语气友好。","回复要连贯。","表达时照顾学生的理解。","讲解要有条理。",
        "用平实的语言来讲。","请保持耐心。","把话说明白。","请仔细检查。","写好再读一遍。",
    ]
    table={0:""}
    for phrase in lines_:
        for size,base in list(table.items()):
            value=base+phrase
            n=len(ids("。"+value))-len(ids("。"))
            if n not in table or len(value)>len(table[n]):
                table[n]=value
    return table


def generic(original, revised):
    if original==revised:
        return original
    need=len(encode(revised))
    n=need-len(encode(adjust(original,"。")))+1
    for i in [n,n+1,n-1,n+2,n-2]:
        if i>0 and i in bank():
            val=adjust(original,bank()[i])
            if len(encode(val))==need:
                return val
    raise ValueError((n,need))


def history(item,x):
    loc=item["i"]
    c=card(x)
    by={}
    for event in c["可引用历史"]:
        key=event.split("]")[0].lstrip("[")
        by.setdefault(key,[]).append(event)
    kind=item["kind"]
    detail=item["reason"]
    if kind=="题干" and re.fullmatch(r"\[\d+\]",item["quote"]):
        assert item["quote"].strip("[]") not in by
        detail="原稿提到的题号不在这张卡上。"
    elif kind=="正误":
        k={25:"4144",36:"686",39:"2269"}[loc]
        assert all(e.endswith("错误") for e in by[k])
        detail="旧题["+k+"]的这条记录为答错。"
    elif loc==6:
        assert (c["正确数"],c["相关作答数"])==(31,32)
        detail="同类作答32次，其中31次正确。"
    elif loc==80:
        assert any("等边三角形" in s for s in by["2196"])
        detail="旧题[2196]问等边三角形的内角。"
    elif loc==12:
        assert any(e.endswith("错误") for e in by["4144"])
        detail="旧题[4144]只记录了答错。"
    return detail+FAC[kind]


def build():
    verify_plan()
    assert sha(ORIG)=="ef62ca0262b13816cc806e0d31c951e6b45f080542652db3f94e6854b665b27e"
    assert sha(FACTS)=="a69360abf4f48551d15a277a0ee77dff397dac18918c1a59dc91bc0abfd228a2"
    assert sha(GUIDES)=="7d1cf6d3025ec4ee679fb8f8e6a0f6123f1b9928772e4e65c450243067fad9dc"
    checks=read(G/"experience01/locked.json")
    assert checks["probe"]==sha(CHECKED) and checks["boundaries"]==sha(MARKS)
    facts={r["i"]:r for r in rows(FACTS)}
    mathdata={}
    for line in (HERE/"math.tsv").read_text("utf8").splitlines():
        i,q,phrase,correct=line.split("\t")
        assert int(i) not in mathdata and phrase and correct
        mathdata[int(i)]=(q,phrase,correct)
    assert (len(facts),len(mathdata),len(set(facts)&set(mathdata)))==(63,34,18)
    train,review,probe=[],[],[]
    origin_sha=sha(ORIG)
    for i,(x,y,z,w) in enumerate(zip(rows(FIT),rows(ORIG),rows(CHECKED),rows(MARKS),strict=True),1):
        assert x["id"]==y["id"]==z["id"]==w["id"]
        assert qid(x)==w["q"] and z["i"]==w["i"]==i and y["teacher"]==encode(x["teacher"])
        assert y["prompt"]==encode(x["public"]) and y["gold"]==ids(x["content"])+[151645]
        assert x["teacher"]==z["prompts"]["clean"]
        items=[]
        text=y["response"]
        seq=y["tokens"]
        assert tokenizer().decode(seq,skip_special_tokens=False)==text
        if i in facts:
            v=facts[i]
            assert v["src"]==origin_sha and v["id"]==x["id"] and v["q"]==qid(x)
            items.append(dict(kind=v["kind"],quote=v["quote"],reason=history(v,x)))
        if i in mathdata:
            q,phrase,correct=mathdata[i]
            assert q==qid(x) and "image_" not in header(x)
            items.append(dict(kind="数学",quote=phrase,reason=correct))
        for m in items:
            quote=m["quote"]
            assert text.count(quote)==1, (i,quote)
            left=text.index(quote)
            right=left+len(quote)
            a,b=bounds(tokenizer(),seq,text,left,right)
            m.update(start=a,end=b,char=[left,right],coverage=tokenizer().decode(seq[a:b],skip_special_tokens=False))
        items.sort(key=lambda v:v["start"])
        addition="".join(m["reason"] for m in items)
        prompt=adjust(x["teacher"],addition)
        neutral=generic(x["teacher"],prompt)
        assert (prompt==neutral)==(not items)
        assert len(encode(neutral))==len(encode(prompt))
        assert max(len(encode(p)) for p in (neutral,prompt))+192<=32768
        markers=[dict(kind=m["kind"],quote=m["quote"]) for m in items]
        row=dict(x,teacher=prompt,markers=markers)
        train.append(row)
        match=locate(row,seq,tokenizer())
        if items:
            assert match and match["text"]==items[0]["quote"] and match["how"]=="literal"
            assert match["start"]==items[0]["start"] and match["end"]==items[0]["end"]
        tail=w["good"]
        assert z["target"][tail["start"]:tail["end"]]==tail["token_ids"]
        review.append(dict(i=i,id=x["id"],q=qid(x),markers=items,tail=tail,addition=addition,
                           image="image_" in header(x),extra=len(encode(prompt))-len(y["teacher"])))
        probe.append(dict(i=i,id=x["id"],sample=seq,target=z["target"],
                          focus=dict(sample=match["start"] if match else 0,target=tail["start"]),
                          prompts=dict(clean=x["teacher"],generic=neutral,feedback=prompt)))
    return train,review,probe


def lock(tag):
    d=R/tag
    d.mkdir()
    train,review,probe=build()
    counts=Counter(m["kind"] for x in review for m in x["markers"])
    config=dict(n=len(train),annotated=sum(bool(x["markers"]) for x in review),
                with_image=sum(x["image"] for x in review), kinds=dict(counts),
                lengths=[x["extra"] for x in review], source=sha(ORIG),history=sha(FACTS),
                math=sha(HERE/"math.tsv"),window=sha(HERE/"window.py"),teacher=sha(HERE/"feedback.py"),
                policy=sha(R/"反馈与位置约定.md"), plan=sha(R/"plan.json"))
    assert (config["n"],config["annotated"],config["with_image"])==(128,79,46)
    for name,items in [("train",train),("review",review),("probe",probe)]:
        file=d/(name+".jsonl")
        lines(file,items)
        config[name]=sha(file)
    dump(d/"locked.json",config)
    print(tag,config["n"],config["annotated"],counts)


def checked():
    c=read(F/"locked.json")
    assert c["source"]==sha(ORIG) and c["history"]==sha(FACTS) and c["math"]==sha(HERE/"math.tsv")
    assert c["plan"]==sha(R/"plan.json") and c["policy"]==sha(R/"反馈与位置约定.md")
    assert c["teacher"]==sha(HERE/"feedback.py") and c["window"]==sha(HERE/"window.py")
    assert all(c[k]==sha(F/(k+".jsonl")) for k in ("train","review","probe"))
    return c


def add_notes(data,arm):
    assert data==rows(FIT)
    checked()
    if arm=="experience":
        from .fast import admitted
        return admitted(data)
    assert arm in ("feedback","local")
    return rows(F/"train.jsonl")


if __name__=="__main__":
    lock(*sys.argv[1:])
