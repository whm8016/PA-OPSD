"""A constructive audit of how much past response information is needed for a factual reference."""
from itertools import groupby,combinations,product
from math import comb
from collections import Counter,defaultdict
import numpy as np
from .stream import full_data
from .io import sha,rows,read,lines,use,write
from . import SEED,ROOT

def rank_bits(bits):
    hits=[j for j,b in enumerate(bits) if b]
    return sum(comb(v,j) for j,v in enumerate(hits,start=1))

def unrank(n,k,index):
    assert 0<=k<=n and 0<=index<comb(n,k)
    out=[0]*n
    for j in range(n-1,-1,-1):
        if k>0 and comb(j,k)<=index:
            index-=comb(j,k);out[j]=1;k-=1
    assert index==0 and k==0
    return out

def groups(ev,y):
    account=[];cache={};decoded={}
    for u,seq in groupby(ev,lambda r:r['u']):
        for t,items in groupby(seq,lambda r:r['t']):
            g=sorted([r for r in items if r['first']],key=lambda r:int(r['q']))
            if not g:continue
            ids=[e['i'] for e in g];n=len(ids)
            assert n==len(set(e['q'] for e in g))
            bits=[int(y[i]) for i in ids];k=sum(bits)
            rank=rank_bits(bits);b=(comb(n,k)-1).bit_length()
            assert 0<=rank<2**b
            payload=(bin(rank)[2:].zfill(b) if b else '')
            restored=unrank(n,k,int(payload or '0',2))
            assert bits==restored and len(payload)==b
            group=len(account)
            for j,i in enumerate(ids):
                cache[i]=group
                decoded[i]=restored[j]
            account.append(dict(g=group,u=u,t=t,n=n,k=k,ids=ids,bits=b,payload=payload))
    assert len(decoded)==sum(e['first'] for e in ev)
    return account,cache,decoded

def feasible(batches,signs):
    # Evidence slots can belong to the same time block. A joint completion is required.
    degrees=defaultdict(list)
    for b,r in zip(batches,signs,strict=True):degrees[b['g']].append(r)
    total=1
    for b in {b['g']:b for b in batches}.values():
        ref=degrees[b['g']]
        k=b['k']-sum(ref);n=b['n']-len(ref)
        if not 0<=k<=n:return 0
        total*=comb(n,k)
    return total

def check(e,account,cache,decoded):
    assert all(i in cache for i in e['old'])
    a,b=[account[cache[i]] for i in e['old']]
    assert a['u']==b['u']==e['u'] and max(a['t'],b['t'])<e['t']
    assert e['correct']==[decoded[i] for i in e['old']]
    options=[];reachable=Counter()
    code=e['code']
    for ys in product([0,1],repeat=2):
        ways=feasible([a,b],ys)
        if ways:
            target=code[0]+''.join(('1' if y else '2') if old!='0' else '0' for old,y in zip(code[1:],ys))
            options.append(dict(truth=list(ys),ways=ways,code=target))
            reachable[target]+=ways
    expected=comb(a['n'],a['k'])*(1 if a['g']==b['g'] else comb(b['n'],b['k']))
    assert sum(reachable.values())==expected and code in reachable and any(x['truth']==e['correct'] and x['code']==code for x in options)
    blocks=[dict(g=x['g'],t=x['t'],n=x['n'],k=x['k']) for x in (a,b)]
    link=sum(k!='0' for k in code[1:])
    missing=sum(z!='0' and 0<x['k']<x['n'] for x,z in zip((a,b),code[1:]))
    assert (missing>0)==(len(reachable)>1)
    return dict(**{k:e[k] for k in ('i','u','q','qs','t','old','cluster','part','current','correct','code')},
        blocks=blocks,same_batch=a['g']==b['g'],options=options,compatible=reachable,
        ambiguous=len(reachable)>1,link=link,missing=missing)

def summarize(xs):
    n=len(xs);links=sum(x['link'] for x in xs);miss=sum(x['missing'] for x in xs)
    return dict(n=n,people=len({x['u'] for x in xs}),ambiguous=sum(x['ambiguous'] for x in xs),
        people_ambiguous=len({x['u'] for x in xs if x['ambiguous']}),queries_with_link=sum(x['link']>0 for x in xs),
        missing=miss,links=links,known=links-miss,same=sum(x['same_batch'] for x in xs),actions=Counter(len(x['compatible']) for x in xs),
        signs=Counter(len(x['options']) for x in xs),current=sum(x['current'] for x in xs),
        current_ambiguous=sum(x['current'] and x['ambiguous'] for x in xs))

def local_pairs(data):
    by=defaultdict(list)
    for e in data:
        info=[(q,b['n'],b['k']) for q,b in zip(e['qs'][1:],e['blocks'])]
        k=(e['q'],tuple(sorted(info)),e['same_batch'])
        by[k].append((e['i'],e['u'],e['code'][0]+''.join(y for _,y in sorted(zip(info,e['code'][1:])))))
    return [dict(i=[a[0],b[0]],u=[a[1],b[1]],labels=[a[2],b[2]],matched=k) for k,s in by.items()
            for a,b in combinations(s,2) if a[1]!=b[1] and a[2]!=b[2]]

def run(out,panel):
    ev,y,p,it,qm=full_data(True)
    account,cache,decoded=groups(ev,y)
    cases=[check(r,account,cache,decoded) for r in rows(use(panel,'samples.jsonl'))]
    lines(out/'samples.jsonl',cases)
    lines(out/'blocks.jsonl',account)
    checked=[x for x in cases if x['u']>420]
    pairs=local_pairs(checked)
    lines(out/'pairs.jsonl',pairs)
    stats={}
    for k,fn in [('train',lambda u:u<=420),('stage',lambda u:420<u<=560),('dev',lambda u:560<u<=700),
                 ('alltest',lambda u:u>420),('all',lambda u:True)]:
        people=Counter()
        for a in account:
            if fn(a['u']):people[a['u']]+=a['bits']
        n=sum(a['n'] for a in account if fn(a['u']))
        stats[k]=dict(actions=summarize([r for r in cases if fn(r['u'])]),bits=sum(people.values()),
            first=n,learners=len(people),bit_avg=float(np.mean(list(people.values()))),
            quartiles=np.quantile(list(people.values()),[.25,.5,.75]).tolist())
        print(k,n,sum(people.values()),stats[k]['actions']['ambiguous'],stats[k]['actions']['n'])
    write(out/'verified.json',dict(panel=sha(use(panel,'samples.jsonl')),plan=sha(ROOT/'证据可恢复性.md'),recovered=len(decoded),
          n_blocks=len(account),users=len(p),pairs=len(pairs),stats=stats))
