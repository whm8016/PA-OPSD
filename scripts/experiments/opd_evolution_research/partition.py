"""Component-wise split. No scores, original prefix labels, Dev outcomes or responses used."""
from collections import Counter
import random
from .common import *
def keys(x):
    return [x['q']]+[y['q'] for y in x['history']]
def component(pairs):
    groups=[]
    for key,values in pairs.items():
        c=set(values);i={key}
        for v,k in list(groups):
            if v&c:
                c|=v;i|=k;groups.remove((v,k))
        groups.append((c,i))
    return groups
def run(out,bank):
    records=rows(use(bank,'observations.jsonl'))
    index=BASE/'step_state_20261218_r1'
    files=[seal(index/(a+'01')/b) for a in ['inventory','replica'] for b in ['items.jsonl','samples.jsonl']]
    pool,train,ext,held=map(rows,files)
    items={k['q']:k for k in pool+ext}
    assert len(held)==280 and len(train)==420 and not {r['id'] for r in train}&{r['id'] for r in held}
    lookup={x['idx']:x for x in records}
    assert all(x['id']==train[x['u']-1]['id'] for x in records)
    def tokens(qs):
        return {k+items[q][k] for q in qs for k in ('q','cluster','template')}
    target=tokens([r['current'] for r in held])
    allq={i:tokens(keys(x)) for i,x in lookup.items()}
    filtered={i:z for i,z in allq.items() if not z&target}
    groups=component(filtered)
    print('eligible',len(filtered),[len(g) for a,g in groups])
    assert len(filtered)==54
    rng=random.Random(1218)
    families=Counter(lookup[i]['annotation']['family'] for i in filtered)
    def discrepancy(a):
        ct=Counter(lookup[i]['annotation']['family'] for i in a)
        return sum((ct[k]-n*32/len(filtered))**2/n for k,n in families.items())
    proposals=set()
    for _ in range(5000):
        current=()
        for _,g in rng.sample(groups,len(groups)):
            if len(current)+len(g)<=32:current+=tuple(g)
        if len(current)==32:proposals.add(tuple(sorted(current)))
    fit=set(min(sorted(proposals),key=discrepancy))
    validation=set(filtered)-fit
    assert len(validation)==22
    assert not (set.union(*(allq[i] for i in fit))&set.union(*(allq[i] for i in validation)))
    def role(i):return 'fit' if i in fit else 'validation' if i in validation else 'replay_only'
    result=[dict(idx=i,q=x['q'],id=x['id'],u=x['u'],role=role(i),cluster=x['cluster'],
        history=keys(x)[1:],family=x['annotation']['family'],overlap=sorted(target&allq[i])) for i,x in lookup.items()]
    lines(out/'samples.jsonl',result)
    info=dict(bank=bank,hashes={str(q):sha(q) for q in files},components=[sorted(i) for c,i in groups],
      eligible=len(filtered),fit=sorted(fit),validation=sorted(validation),excluded=sorted(set(lookup)-set(filtered)),
      n_cases=len(proposals),seed=1218,counts=Counter(x['role'] for x in result),api=0,steps=0)
    write(out/'info.json',info)
    print({k:v for k,v in info.items() if k not in ('hashes','components')})
