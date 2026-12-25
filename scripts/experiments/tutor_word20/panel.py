"""Only the two original prompts, with both outcomes tested regardless of label."""
from . import TRANSFER,rows,read,sha
from ..tutor_transfer20.panel import panel,ids
from ..tutor_harness20.design import tokenizer

STEMS=(("verb","答","对了。","错了。"),("noun","的作答结果是","正确的。","错误的。"),
       ("field","的作答记录为“","正确”。","错误”。"))

def split_pair(a,b):
    n=next(j for j,(x,y) in enumerate(zip(a,b)) if x!=y)
    assert n and n<min(len(a),len(b))
    return a[:n],a[n:],b[n:]

def queries(numbers):
    out=[]
    t=tokenizer()
    for key,phrase,y,n in STEMS:
        for num in numbers:
            prompt=f"小同学，[{num}]这道题你之前"+phrase
            answers=[ids(prompt+z) for z in (y,n)]
            pre,a,b=split_pair(*answers)
            for letter,post,text in (("yes",a,y),("no",b,n)):
                assert t.decode(pre+post)==prompt+text
                out.append(dict(key=key+"_"+num,style=key,answer=letter,num=num,pre=pre,target=post,
                                text=prompt+text))
    assert len(out)==12
    assert [len(q['target']) for q in out]==[3,2,3,2,2,3,2,3,2,2,2,2]
    return out

def roster():
    src=TRANSFER/"initial01"
    assert read(src/"verified.json")["bind"]==sha(src/"payload/bind.json")
    assert read(src/"payload/bind.json")["sha"]["panel.jsonl"]==sha(src/"payload/panel.jsonl")
    items=panel()
    assert items==rows(src/"payload/panel.jsonl")
    selected=[]
    for r in items:
        if not r["swap"]:continue
        nums=r["swap"]["nums"]
        assert len(nums)==2 and nums[0]!=nums[1]
        y=dict(id=r["id"],qid=r["qid"],nums=nums)
        qs=queries(nums)
        for name in ("orig","swap"):
            x=r[name]
            y[name]=dict(prompt=x["prompt"],public=x["public"],queries=qs)
        selected.append(y)
    assert len(selected)==85 and len({r["id"] for r in selected})==85
    assert len({r["qid"] for r in selected})==64
    return selected
