"""Find earlier problems with a verifiable contrast, without looking at the target label."""
from collections import Counter,defaultdict
from ..math_state.common import public,TRAIN_HASH,template
from ..math_state.panel import origins
from ..math_state.state import event,valid
from ...tutor_repair.task import add,write

MORE=["1101","1102","2276","2189","1125","1120","2288","2291"]

def run(out):
    samples=public()
    parents,trained=origins(samples)
    result=defaultdict(Counter)
    questions={}
    by_id={}
    for i,(p,c,h) in enumerate(samples,1):
        now=event(c,200,True)
        if now.q not in MORE:
            continue
        before=valid(now,[event(t,j) for j,t in enumerate(h,1)])
        old={v.q:v for v in before if v.tags & now.tags or v.math.families() and set(v.math.families())&set(now.math.families())}
        row=parents[p["sample_id"]]
        add(out/"rows.jsonl",dict(i=i,q=now.q,old=list(old),live3=row["i"] in trained))
        for k,t in old.items():
            by_id[k]=t.body
        result[now.q].update(list(old))
        questions[now.q]=now.body
    for q,a in result.items():
        print(q,questions[q])
        for k,n in a.most_common(70):
            add(out/"frequent.jsonl",dict(q=q,old=k,body=by_id[k],n=n,same=template(questions[q])==template(by_id[k])))
    write(out/"summary.json",dict(train=TRAIN_HASH,questions=questions))
