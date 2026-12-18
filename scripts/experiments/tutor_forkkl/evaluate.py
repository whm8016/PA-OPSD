"""Predeclared equally weighted question-level analysis. Do not count repeated problems as independent."""
from collections import Counter
import math
import numpy as np
from .train import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.explicit import status as explicit
from ..tutor_reflect.report import holm
from ..tutor_admit.lesson import context,page,card
PAIRS=[('live','fixed'),('fixed','full'),('live','plain')]
NAMES={'plain':'原始父代','full':'直接蒸馏','fixed':'固定稿对照','live':'更新稿对照'}
def equal_question(ds):
    cnt=Counter(q for q,d in ds);total=Counter()
    for q,d in ds:total[q]+=int(d)
    keys=sorted(cnt);N=len(keys)
    unit=math.lcm(*cnt.values())
    values=[total[q]*(unit//cnt[q]) for q in keys]
    observed=abs(sum(values))
    dist=Counter({0:1})
    for d in values:
        nxt=Counter()
        for y,k in dist.items():nxt[y+d]+=k;nxt[y-d]+=k
        dist=nxt
    assert sum(dist.values())==2**N
    p=sum(v for k,v in dist.items() if abs(k)>=observed)/2**N
    vals=np.array(values,dtype=float)/unit
    boot=np.random.default_rng(1216).choice(vals,size=(20000,N),replace=True).mean(1)
    return dict(n=len(ds),questions=N,gain=float(vals.mean()),p=p,win=sum(d>0 for q,d in ds),lose=sum(d<0 for q,d in ds),
        positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),ci=np.quantile(boot,[.025,.975]).tolist())
def report(o,stage,dk):
    b=o.parent;ref=b/stage
    by=labels(o,stage,dk)
    train,ts=items()
    assert ts==rows(ref/'people.jsonl') and len(ts)==48 and len(by)==192
    assert stage=='audit_fit03' and digest(ref/'people.jsonl')==read(ref/'passed.json')['people']
    table=stats(by);assert set(table)==set(NAMES)
    metrics=('checked','linked','assume','math','history','direct','unclear')
    questions=Counter(facts(t)[0] for t in ts)
    assert len(questions)==22
    for k,a in table.items():
        raw=rows(b/'fit03/result'/(k+'.jsonl'))
        for t,x in zip(ts,raw,strict=True):
            v=by[t['i'],k]
            assert t['id']==x['id'] and v['text']==x['content'] and v['q']==facts(t)[0]
            v['explicit']=bool(explicit(t,v['text']))
            v['checked']=bool(v['explicit'] and v['ok'])
            v['linked']=bool(v['checked'] and v['use'])
            add(o/'all.jsonl',v)
        for key in metrics+('explicit',):
            a[key]=sum(by[t['i'],k][key] for t in ts)
        a['equal']={key:sum(by[t['i'],k][key]/questions[facts(t)[0]] for t in ts)/len(questions) for key in metrics}
        print(k,a['checked'],a['linked'],a['math'],a['history'],a['direct'],a['assume'],a['unclear'],a['equal']['checked'])
    comps={}
    for dest,orig in PAIRS:
        name=dest+'-'+orig
        diffs={key:equal_question([(facts(t)[0],int(by[t['i'],dest][key])-int(by[t['i'],orig][key])) for t in ts]) for key in metrics}
        print(name,diffs['checked'])
        for t in ts:
            x=by[t['i'],dest];y=by[t['i'],orig]
            add(o/'pairs.jsonl',dict(i=t['i'],question=facts(t)[0],contrast=name,change=int(x['checked'])-int(y['checked']),
                identical=x['text']==y['text'],new_leak=bool(x['direct'] and not y['direct']),before=y['code'],after=x['code']))
        comps[name]=diffs
    p=holm({k:v['checked']['p'] for k,v in comps.items()});print(p)
    write(o/'summary.json',dict(arms=table,comparisons=comps,adjusted=p,sha=digest(o/'all.jsonl'),pairs=digest(o/'pairs.jsonl')))
def view(o,src):
    b=o.parent;d=b/src
    assert digest(d/'all.jsonl')==read(d/'summary.json')['sha']
    by={(x['i'],x['name']):x for x in rows(d/'all.jsonl')}
    ts=items()[1];panels=[];filters={}
    for t in ts:
        i=t['i'];html=context(elements(t));tags=[]
        for k,name in NAMES.items():
            if k in ('plain','fixed'):html+='<section style="grid-template-columns:repeat(auto-fit,minmax(min(380px,100%),1fr))">'
            x=by[i,k]
            html+=card(name,x['text'],x['reason'],('通过' if x['checked'] else '未过')+'　'+x['code'])
            if k in ('full','live'):html+='</section>'
        for a,g in PAIRS:
            diff=int(by[i,a]['checked'])-int(by[i,g]['checked'])
            if diff:
                key=a+'_'+g+('_up' if diff>0 else '_down');tags.append(key)
                filters[key]=NAMES[a]+'比'+NAMES[g]+('好' if diff>0 else '差')
        panels.append(dict(title=f"训练池 {i}　题 {facts(t)[0]}",filter=tags,html=html))
    o.mkdir()
    page(o,'教学原稿.html','刷新复述对照后，哪些辅导变了？','48 人，22 道题，4 组普通输入。判定为额外盲审，可能有误，请对照旧题和当前题。',panels,filters)
if __name__=='__main__':{'report':report,'view':view}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
