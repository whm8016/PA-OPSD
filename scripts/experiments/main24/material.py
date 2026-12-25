"""Audit the streams which actually contain question ids. No inference or labeling."""
from collections import Counter
import re
import sys

from ..dk_joint42 import header,card,qid
from . import FIT,J,OLD,R,rows,read,lines,dump,sha,verify_plan
from .feedback import F,checked


def labels(s):
    return set(re.findall(r"[\[【]\s*(\d+)\s*[\]】]",s))


DEMO="教学示范中可参考的片段（仅供备课）\n"
RULE="请按给定学情和指定策略写给学生"
VOCAB=r"掌握|一眼就|熟练|算得.{0,3}快"


def build(tag):
    verify_plan()
    checked()
    dst=R/tag
    dst.mkdir()
    data=[]
    audit=[]
    cases=[]
    for i,(x,original,y,z,v) in enumerate(zip(rows(FIT),rows(J/"a.jsonl"),rows(OLD/"result/rollouts.jsonl"),
                 rows(F/"train.jsonl"),rows(F/"review.jsonl"),strict=True),1):
        assert x["id"]==original["id"]==y["id"]==z["id"]==v["id"]
        assert x["public"]==original["public"]==z["public"] and x["teacher"]==original["teacher"]
        assert x["teacher"][0]==x["public"][0] and len(x["teacher"])==len(x["public"])==2
        pub=x["public"][1]["content"]
        old=x["teacher"][1]["content"]
        assert old.startswith(pub) and z["teacher"][1]["content"].startswith(old)
        tail=old[len(pub):]
        assert tail.count(DEMO)==tail.count(RULE)==1
        start,after=tail.split(DEMO)
        fragment,closing=after.split(RULE)
        previous={h.splitlines()[0][1:-1] for h in card(x)["可引用历史"]}
        correct={h.splitlines()[0][1:-1] for h in card(x)["可引用历史"] if h.endswith("结果: 正确")}
        assert correct<=previous
        content=x["content"]
        sources=dict(public=pub,teacher_extra=tail,example=fragment,restriction=closing,ce=content,
                     online=y["response"],feedback=v["addition"])
        known={k:sorted(labels(s)-{qid(x)}) for k,s in sources.items()}
        assert set(known["public"])==previous
        info=dict(i=i,id=x["id"],q=qid(x),changed=content!=original["content"],references=known,
                  permitted=sorted(correct),rule_matches=correct==set(known["restriction"]),
                  has_math="数学联系：" in start,has_start="数学切入点：" in start,
                  cues={k:bool(re.search(VOCAB,s)) for k,s in sources.items()},
                  flags=[v["kind"] for v in v["markers"]])
        data.append(info)
        if any(info["cues"].values()):
            audit.append(dict(i=i,id=x["id"],sentences={k:[m.group() for m in
                re.finditer(r"[^。！？\n]*(?:"+VOCAB+r")[^。！？\n]*",s)] for k,s in sources.items()}))
        if i in (5,109):
            cases.append(dict(i=i,current=header(x),old=card(x)["可引用历史"],hint=start,teacher_excerpt=fragment,
                     closing=RULE+closing,hard_target=content,online=y["response"],correction=v["addition"],
                     labels=[m["quote"] for m in v["markers"]]))
    assert len(data)==128 and sum(x["changed"] for x in data)==115
    for k,v in [("coverage",data),("cues",audit),("examples",cases)]:
        lines(dst/(k+".jsonl"),v)
    summary={}
    for name,sel in [("all",data),("replaced",[x for x in data if x["changed"]]),
                     ("fallback",[x for x in data if not x["changed"]])]:
        summary[name]=dict(n=len(sel),reference={k:sum(bool(z["references"][k]) for z in sel) for k in sources},
            cue={k:sum(z["cues"][k] for z in sel) for k in sources},
            exact=sum(z["rule_matches"] for z in sel),math=sum(z["has_math"] for z in sel),
            entry=sum(z["has_start"] for z in sel))
    dump(dst/"verified.json",dict(api=0,fit_reused=128,dev=0,probe=0,updates=0,
        sources=summary,pattern=VOCAB,file=sha(FIT),old=sha(OLD/"result/rollouts.jsonl"),
        lock=sha(F/"locked.json"),files={p.name:sha(p) for p in dst.glob("*.jsonl")}))
    print(summary)


if __name__=="__main__":
    build(sys.argv[1])
