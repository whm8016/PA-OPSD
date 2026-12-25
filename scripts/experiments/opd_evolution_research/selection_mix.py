"""Exact response allocation with the per-item opening counts held fixed."""
from collections import Counter,defaultdict
from math import comb
from fractions import Fraction
from .common import *
PLAN='同题开场拆分约定.md'

def counts(deltas,take):
    # Number of subsets with given size and sum. Each unit is a distinct person.
    assert 0<=take<=len(deltas)
    z=Counter({(0,0):1})
    for d in deltas:
        assert d in (-1,0,1)
        z.update({(a+1,x+d):c for (a,x),c in z.items() if a<take})
    h=Counter({x:c for (a,x),c in z.items() if a==take})
    assert sum(h.values())==comb(len(deltas),take)
    return h

def summary(items,keys,key,arm):
    groups=defaultdict(list)
    for t in items:groups[tuple(t[k] for k in keys)].append(t)
    records=[];hist={0:1};target=0;expect=Fraction()
    for id,g in groups.items():
        a,b=([int(t['methods'][u][key]) for t in g] for u in 'AB')
        d=[x-y for x,y in zip(a,b,strict=True)]
        use_a=[t['choices'][arm]=='A' for t in g]
        assert all(t['choices'][arm] in 'AB' and t['methods'][arm][key]==(x if c else y)
                   for c,t,x,y in zip(use_a,g,a,b,strict=True))
        n,k=len(g),sum(use_a)
        h=counts(d,k);r=Counter()
        for u,v in hist.items():
            for x,w in h.items():r[u+x+sum(b)]+=v*w
        hist=r
        true=sum(b)+sum(t for t,z in zip(d,use_a) if z)
        mu=sum(b)+Fraction(sum(d)*k,n)
        target+=true;expect+=mu
        records.append(dict(cell=id,n=n,idx=[t['idx'] for t in g],a=k,chosen=use_a,deltas=d,
            mixed=0<k<n,informative=len(h)>1,actual=true,expected=float(mu),difference=float(true-mu)))
    total=sum(hist.values())
    assert target in hist and target==sum(t['methods'][arm][key] for t in items)
    assert expect==Fraction(sum(x*t for x,t in hist.items()),total)
    def quantile(m):
        s=0
        for x in sorted(hist):
            s+=hist[x]
            if s*40>=m*total:return x
        raise AssertionError('quantile')
    return dict(n=len(items),cells=len(groups),count_A=sum(z['a'] for z in records),
        mixed=sum(z['mixed'] for z in records),people=sum(z['n'] for z in records if z['mixed']),
        varies=sum(z['informative'] for z in records),changing=sum(z['n'] for z in records if z['informative']),
        actual=target,expected=float(expect),difference=float(target-expect),histogram=dict(sorted(hist.items())),
        possibilities=total,central95=[quantile(1),quantile(39)]),records

def parts(stats,x):
    j,b=stats['J'],stats[x]
    v=[j['difference'],j['expected']-b['expected'],-b['difference']]
    raw=j['actual']-b['actual']
    assert abs(raw-sum(v))<1e-9
    return dict(raw=raw,allocation=v[0],proportion=v[1],other_allocation=v[2])

def run(out,source):
    meta=read(use(source,'info.json'))
    select=[r for r in rows(use(meta['inputs'],'samples.jsonl')) if r['field']=='J' and r['model'] in meta['models']]
    ref={(t['model'],t['idx']):t for t in select}
    data=defaultdict(list);items=[]
    for t in rows(use(source,'samples.jsonl')):
        y=ref[t['model'],t['idx']]
        assert all(t[k]==y[k] for k in ('q','u','cluster','image','old_overlap'))
        t['prediction']=y['prediction'];data[t['model']].append(t);items.append(t)
    assert len(items)==meta['rows']==len(ref)==len(select)
    assert len({tuple((r['idx'],r['q'],r['prediction'],r['choices']['J']) for r in g) for g in data.values()})==1
    result={};logs=[]
    for m,g in data.items():
        assert len({r['u'] for r in g})==len(g)==140
        text=[t for t in g if not t['image']]
        fresh=[t for t in text if not t['old_overlap']]
        result[m]=res={}
        for name,group in [('text',text),('fresh',fresh),('all',g)]:
            res[name]={}
            for cond,keys in [('item',['q']),('front',['q','prediction'])]:
                res[name][cond]=b={}
                for key in (('unsupported','stop_question') if name=='all' else ('joint','finished','joint_question')):
                    ss={}
                    for arm in 'JTD':
                        ss[arm],z=summary(group,keys,key,arm)
                        logs.extend(dict(model=m,panel=name,metric=key,arm=arm,condition=cond,**v) for v in z)
                    b[key]=dict(stats=ss,JT=parts(ss,'T'),JD=parts(ss,'D'))
        print(m,[(x,round(res['text'][x]['joint']['JT']['allocation'],3)) for x in ('item','front')])
    lines(out/'samples.jsonl',items);lines(out/'groups.jsonl',logs)
    write(out/'summary.json',result)
    write(out/'info.json',dict(source=source,n=len(items),groups=len(logs),plan=sha(ROOT/PLAN),api=0,steps=0))
