"""Exact check of student-pair versus question weighting, independent of the matrix implementation."""
from .common import *
from fractions import Fraction
from itertools import combinations,product
from statistics import fmean
def compare(a,b):return 1 if a-b>1.e-9 else -1 if b-a>1.e-9 else 0
def overall(t,arm,table):
    v=t['values'][arm]
    return table[t['u'],arm] if v==None else v['overall_score']
def per_question(g):
    gaps=[(t['u'],a) for t in g for a in ['ask','hint'] if t['values'][a]==None]
    r=[]
    for a in product(range(1,6),repeat=len(gaps)):
        fill=dict(zip(gaps,a))
        d={t['u']:overall(t,'ask',fill)-overall(t,'hint',fill) for t in g}
        z=Counter(compare(x['score']['own'],y['score']['own'])*compare(d[x['u']],d[y['u']]) for x,y in combinations(g,2))
        total=sum(z.values());assert total==len(g)*(len(g)-1)//2
        r.append((Fraction(z[1]-z[-1],total),z[1],z[0],z[-1]))
    return r
def summarize(g):
    allout={}
    for name,weight in [('question',lambda x:1),('student',lambda x:x['n']),('pair',lambda x:x['pairs'])]:
        denom=sum(weight(x) for x in g)
        margins=[sum(x[k]*weight(x) for x in g)/denom for k in ['min','max']]
        allout[name]=dict(weight=denom,exact=[str(x) for x in margins],limits=[float(x) for x in margins])
    return allout
def run(out,order,original):
    cfg=load(pin(order,root=NEW));stage=cfg['source'];g=rows(pin(stage,'samples.jsonl'))
    groups=rows(pin(original,'samples.jsonl'))
    assert len(g)==len(groups)==140
    for a,b in zip(g,groups,strict=True):
        assert all(b[k]==a[k] for k in ['u','q','score','image','choice','prediction','values'])
    ref=[x for x in rows(pin(order,'samples.jsonl',NEW)) if x['scope']=='all']
    outrows=[];extra=[];data=[]
    for x in ref:
        t=[z for z in groups if z['q']==x['q']]
        assert sorted(z['u'] for z in t)==x['members']
        r=per_question(t);lo=min(p[0] for p in r);hi=max(p[0] for p in r)
        assert all(abs(float(k)-z)<1e-9 for k,z in zip((lo,hi),x['ranges']['own']))
        assert len(set(v['image'] for v in t))==1
        z=dict(q=x['q'],image=t[0]['image'],stem=t[0]['stem'],n=len(t),pairs=x['pairs'],
               counts={key:list(map(fun,zip(*(v[1:] for v in r)))) for key,fun in [('low',min),('high',max)]},
               ask_hint=Counter(v['ask']['label']['action']+v['hint']['label']['action'] for v in t),
               ask_trace=sum(v['ask']['label']['trace'] for v in t),ask_chosen=sum(v['choice']['own']=='ask' for v in t))
        outrows.append(dict(**z,low=str(lo),high=str(hi)));data.append(dict(**z,min=lo,max=hi))
    common=max(data,key=lambda z:z['pairs'])
    for t in groups:
        if t['q']!=common['q']:continue
        s={v:t['values'][v]['overall_score'] for v in ARMS}
        extra.append(dict(u=t['u'],scores=s,own=t['score']['own'],selection=t['choice']['own'],prediction=t['prediction'],
             labels=[t[k]['label']['code'] for k in ('ask','hint')],change=s[t['choice']['own']]-s['original'],gap=s['ask']-s['hint']))
    flags=dict(all=data,largest=[common],rest=[t for t in data if t is not common],
        with_image=[t for t in data if t['image']],text=[t for t in data if not t['image']])
    report={k:summarize(w) for k,w in flags.items()}
    expected=load(pin(order,'groups.json',NEW))['all']['estimates']['own']['bounds']
    assert all(abs(v-x)<1e-9 for v,x in zip(expected,report['all']['question']['limits']))
    dump(out/'samples.jsonl',outrows);dump(out/'most_common.jsonl',extra);write(out/'groups.json',report)
    main=next(t for t in outrows if t['q']==common['q'])
    times=Counter(z['selection'] for z in extra)
    loss={k:sum(t['change'] for t in extra if t['selection']==k) for k in times}
    y=dict(n=140,questions=len(data),people=sum(v['n'] for v in data),pairs=sum(v['pairs'] for v in data),
       order=order,source=stage,case=main,choices=times,changes=loss,api=0,updates=0)
    write(out/'verified.json',y)
    print(main,times,loss)
    for k,v in report.items():print(k,[(n,a['weight'],[round(w,4) for w in a['limits']]) for n,a in v.items()])
