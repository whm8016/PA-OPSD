"""Real-record display intervention for the public card only."""
import copy
import json
from collections import Counter


def swap(row):
    """Exchange first success and first error-only, leaving every other byte intact."""
    new=copy.deepcopy(row)
    msg=new["public"][1]
    head,tail=msg["content"].split("学情记录\n")
    raw,end=tail.split("\n预测诊断：")
    current=head.splitlines()[1][1:-1]
    card=json.loads(raw)
    if json.dumps(card,ensure_ascii=False)!=raw:
        raise ValueError("noncanonical serialization")
    history=card["可引用历史"]
    before=Counter(history)
    ids=[r.splitlines()[0][1:-1] for r in history]
    good={i for i,r in zip(ids,history) if r.endswith("结果: 正确")}-{current}
    bad=set(ids)-good-{current}
    if not (good and bad):
        return new,None
    a=next(j for j,x in enumerate(ids) if x in good and history[j].endswith("结果: 正确"))
    b=next(j for j,x in enumerate(ids) if x in bad and history[j].endswith("结果: 错误"))
    history[a],history[b]=history[b],history[a]
    if Counter(history)!=before:
        raise ValueError("record changed")
    msg["content"]=head+"学情记录\n"+json.dumps(card,ensure_ascii=False)+"\n预测诊断："+end
    return new,dict(success=ids[a],wrong=ids[b],a=a,b=b)
