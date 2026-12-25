"""Offline editorial suggestions only. Do not use in the frozen three-arm comparison."""
import sys,re
from collections import Counter
from . import R,DK,read,rows,sha,lines,dump,hidden,card,qid
from .readback import people
from .panel import get_plan
from .data import make_fit
from ..expert21 import encode,engine

DRAFT=R/"备选示范.txt"

def parse(s):
    group={}
    for line in s.strip().splitlines():
        i,question,link,body=line.split(maxsplit=3)
        i=int(i)
        assert (0<=i<128 and i not in group and re.fullmatch(r"\d+",question)
            and re.fullmatch(r"\d+[+-]|-",link) and len(body)>20
            and not re.search(r"\[\d+\]|<\||已经掌握|熟练|最后一步写|你用过|你用了|你当时用|说明你|你当时把|你是用",body))
        mentions=re.findall("没有(?:答对|选对|做对)|答对|选对|做对",body)
        assert (not mentions) if link=="-" else (len(mentions)==1 and
            mentions[0].startswith("没有")==link.endswith("-")), (i,link,mentions)
        group[i]=dict(question=question,link=link,alternative=body)
    return group

def reference(evidence,s):
    if s=="-":return None
    expected="正确" if s.endswith("+") else "错误"
    matches=[h for h in evidence if h.splitlines()[0]=="["+s[:-1]+"]"]
    assert len(matches)==1 and matches[0].endswith("结果: "+expected)
    return matches[0]

def screen(tag,review):
    assert tag.isalnum()
    path=R/tag
    path.mkdir()
    audit=R/review
    control=read(audit/"verified.json")
    assert sha(audit/"targets.jsonl")==control["raw"] and sha(R/control["source"]/"lock.json")==control["audit"]
    source=make_fit()
    assert [x["id"] for x in source]==get_plan()["fit"]
    ls=rows(audit/"targets.jsonl")
    suggestions=parse(DRAFT.read_text("utf8"))
    assert set(suggestions)=={x["i"] for x in ls if not (x["progress"] and not x["unsupported"])}
    allrows=[]
    for i,(x,v) in enumerate(zip(source,ls,strict=True)):
        assert i==v["i"] and x["id"]==v["id"] and x["content"]==v["reply"]
        proposal=suggestions.get(i)
        item=dict(i=i,id=x["id"],question=qid(x),original=v["reply"],old_tokens=v["ntokens"],
            code=v["code"],issue=v["why"],image=v["image"],changed=bool(proposal),input=people(x))
        if proposal:
            assert proposal["question"]==qid(x)
            s=proposal["link"]
            evidence=reference(card(x)["可引用历史"],s)
            t=proposal["alternative"]
            assert t!=v["reply"] and t not in x["public"][-1]["content"]
            ids=encode(t)
            assert engine().decode(ids,skip_special_tokens=False)==t and 0<len(ids)<192
            item.update(**proposal,reference=evidence,new_tokens=len(ids)+1)
        else:item.update(alternative=v["reply"],new_tokens=v["ntokens"])
        allrows.append(item)
    assert len(allrows)==128
    ls=[z for z in allrows if z["changed"]]
    assert len({x["alternative"] for x in ls})==len(ls)==90
    lines(path/"candidates.jsonl",allrows)
    stats=dict(n=len(allrows),changed=len(ls),by_source=dict(Counter(
        "none" if x["link"]=="-" else x["link"][-1] for x in ls)),
        versions=dict(source=sha(DRAFT),verified=sha(audit/"verified.json"),original=sha(DK/"demo.jsonl")),
        hash=sha(path/"candidates.jsonl"),longest_edit=max(x["new_tokens"] for x in ls),old_total=sum(z["old_tokens"] for z in allrows),
        new_total=sum(z["new_tokens"] for z in allrows),source=review,applicable=False,reviewer="Codex AI",
        train=0,forward=0,dev=0,api=0)
    dump(path/"verified.json",stats)
    print(stats)

if __name__=="__main__":
    hidden()
    screen(*sys.argv[1:])
