"""Exact finite-population recovery of a fixed classifier, given matched timestamp totals."""
from itertools import groupby,takewhile,product
from collections import Counter,defaultdict
from math import comb,prod
from functools import lru_cache
from .recoverability import rank_bits,unrank
from .signals import days
from .clock_features import history,core
from .io import rows,read,write,lines,use,sha
from . import ROOT,DIR

def tail(bits):
    return len(list(takewhile(bool,reversed(bits))))

@lru_cache(maxsize=8000)
def options(n,k,r):
    assert 0<=r<=n and 0<=k<=n
    table={}
    for s in range(max(0,k+r-n),1+min(k,r)):
        for c in ([r] if s==r else range(s+1)):
            ways=comb(n-r,k-s)*(1 if c==r else comb(r-c-1,s-c))
            bits=(1,)*r if c==r else (1,)*(s-c)+(0,)*(r-s)+(1,)*c
            assert tail(bits)==c and len(bits)==r and sum(bits)==s and ways>0
            table[s,c]=(ways,bits+(1,)*(k-s)+(0,)*(n-r-k+s))
    assert sum(v[0] for v in table.values())==comb(n,k)
    return table

def brute():
    n_tests=0
    for n in range(11):
        for r in range(n+1):
            dist=Counter((sum(x),sum(x[:r]),tail(x[:r])) for x in product((0,1),repeat=n))
            for k in range(n+1):
                table=options(n,k,r)
                assert {t:a[0] for t,a in table.items()}=={(s,c):w for (kk,s,c),w in dist.items() if k==kk}
                n_tests+=1
    return n_tests

def prepare(person,seq,it,y,mode):
    assert mode in ('O','E')
    tags=set(it[person['current']]['tags'])
    blocks=[]
    for t,vs in groupby(seq,lambda r:r['t']):
        if mode=='E' and t==person['time']:break
        g=list(vs)
        assert (mode=='O' or t<person['time']) and t<=person['time']
        ok=[bool(tags.intersection(it[e['q']]['tags'])) for e in g]
        r=sum(ok);order=sorted(range(len(g)),key=lambda j:not ok[j])
        ids=[g[j]['i'] for j in order]
        real=[int(y[i]) for i in ids]
        n=len(g);k=sum(real)
        opts=options(n,k,r)
        width=(comb(n,k)-1).bit_length()
        payload=rank_bits(real)
        assert real==unrank(n,k,payload)
        blocks.append(dict(t=t,gap=days(person['time'],t),ids=ids,opts=opts,k=k,n=n,r=r,width=width,payload=payload))
    return blocks

def feasible(blocks,revealed=frozenset()):
    # Integer paths hold one witness per reachable state. No bit of an unrevealed label is examined.
    prior={(0,-1.,0):(1,0)}
    expect=1
    for j,b in enumerate(blocks):
        r=b['r'];n=b['n']
        if j in revealed:
            v=unrank(n,b['k'],b['payload'])
            opts={(sum(v[:r]),tail(v[:r])):(1,v)}
        else:
            opts=b['opts']
            expect*=comb(n,b['k'])
        mass=defaultdict(int);example={}
        entries=[(s,c,w,sum(t<<j for j,t in enumerate(v))) for (s,c),(w,v) in opts.items()]
        for (h,g,a),(m,old) in prior.items():
            start=old<<n
            for s,c,ways,i in entries:
                dest=(h+s,b['gap'] if s>0 else g,a+r if c==r else c)
                mass[dest]+=m*ways
                if dest not in example:example[dest]=start|i
        prior={k:(m,example[k]) for k,m in mass.items()}
    assert sum(x[0] for x in prior.values())==expect
    return prior

def unpack(blocks,x):
    response={}
    for b in reversed(blocks):
        bits=[x>>j&1 for j in range(b['n'])]
        assert sum(bits)==b['k']
        response.update(zip(b['ids'],bits,strict=True))
        x>>=b['n']
    assert x==0
    return response

def substitute(original,state):
    h=list(original);h[4],h[7],h[8]=state
    h[5]=h[4]/h[3] if h[3] else -1.
    return h,core(h)

def certified(blocks,key,reverse):
    seq=[j for j,b in enumerate(blocks) if len(b['opts'])>1]
    if reverse:seq.reverse()
    opened=[];cost=0
    for k in seq+[None]:
        if len(set(key.values()))==1:break
        assert k is not None
        opened.append(k);cost+=blocks[k]['width']
        paths=feasible(blocks,set(opened))
        key={e:key[e] for e in paths}
    assert len(set(key.values()))==1
    return dict(answer=next(iter(key.values())),cost=cost,opened=opened)

def states(person,seq,it,y,mode,old):
    blocks=prepare(person,seq,it,y,mode)
    x=feasible(blocks)
    n,h,acc,lag,t,streak=old[0][3:9]
    assert n==sum(b['r'] for b in blocks)
    truth=h,t,streak
    assert truth in x
    assert core(old[0])==old[1]
    assert list(substitute(old[0],truth))==list(old)
    return blocks,x,truth

def one(person,seq,it,y,mode,a,scorer,ref):
    import numpy as np
    old=a['views'][mode]
    blocks,paths,truth=states(person,seq,it,y,mode,old)
    features=[substitute(old[0],x) for x in paths]
    predictions=scorer(a['index'],np.array([r[0] for r in features]),np.array([r[1] for r in features]))
    key=dict(zip(paths,map(str,predictions),strict=True))
    assert key[truth]==ref['pred'][mode]
    mass=Counter();example={}
    for k,(n,witness) in paths.items():
        mass[key[k]]+=n
        example.setdefault(key[k],(k,witness))
    for ans,(s,v) in example.items():
        alt=unpack(blocks,v)
        candidate=history(person,seq,it,alt,mode)
        assert candidate==substitute(old[0],s)
    recent=certified(blocks,key,True)
    earliest=certified(blocks,key,False)
    assert recent['answer']==earliest['answer']==key[truth]
    actual=key[truth];vote=min(mass,key=lambda c:(-mass[c],c))
    unc={k:len(set(z[j] for z in paths)) for j,k in enumerate(['hits','last','run'])}
    return dict(n=len(blocks),truth=truth,answer=actual,vote=vote,unc=unc,ambiguous=len(mass)>1,states=len(paths),
           mass=mass,witness=example,total=sum(mass.values()),allbits=sum(b['width'] for b in blocks),
           variable=sum(b['width'] for b in blocks if len(b['opts'])>1),early=earliest,recent=recent)

def build(cases,y,tr,mode):
    import numpy as np
    from scipy.sparse import hstack,vstack
    from .clock_fit import features,router,fit_pair,readout,audit
    get=lambda key:np.array([r[key] for r in cases])
    q=get('q');t=get('text')
    h,c=[np.array([r['views'][mode][j] for r in cases]) for j in (0,1)]
    vec,(tok,ss)=features((t,h,c,get('prior'),.5*get('personal')),tr)
    mat=vec[0]
    tree=router.fit_tree(c[tr][:,[0,1,6,3,4,5]],y[tr],2,16)
    clf,_=fit_pair(mat,y,q,tr,0)
    stats=audit(clf,mat,tr,y,mat.shape[1])
    text=tok.transform(t)
    def predict(i,x,z):
        words=text[np.full(len(x),i,dtype=int)]
        xx=hstack((words,ss[0].transform(x),.3*ss[1].transform(z)),format='csr')
        return readout(tree,z,clf.predict(xx))
    return predict,stats

def run(out,mode,checked=None):
    import numpy as np
    from .clock_fit import TRAIN,FOLDS,data
    from .stream import full_data
    s=dict(code=sha(DIR/'identify.py'),clock=sha(use('clock01','samples.jsonl')),training=sha(TRAIN),folds=sha(FOLDS),
       predictions=sha(use('diag01','predictions.jsonl')),tests=brute(),plan=sha(ROOT/'诊断可恢复性约定.md'),api=0)
    write(out/'settings.json',s)
    ev,y,people,it,_=full_data(True)
    a=rows(use('clock01','samples.jsonl'));ref=rows(use('diag01','predictions.jsonl'))
    t=np.array([data.assistant_target(z)['diagnosis'] for z in rows(TRAIN)])
    parts=read(FOLDS)['folds']+[[list(range(420)),list(range(420,700))]]
    if mode=='smoke':parts=[(parts[0][0],parts[0][1][:16])]
    else:assert mode=='full' and read(use(checked,'settings.json'))==s
    lines(out/'samples.jsonl',[dict(train=r,test=v) for r,v in parts])
    totals=[];audits=[]
    for tr,te in parts:
        assert not set(a[k]['q'] for k in tr)&set(a[k]['q'] for k in te)
        assert not set(tr)&set(te)
        records={i:{k:a[i][k] for k in ('index','q','id','ties','refilled','support','coded')} for i in te}
        for m in ('O','E'):
            fn,fit=build(a,t,np.array(tr),m)
            audits.append(dict(group=len(audits)//2,mode=m,**fit))
            for i in te:
                assert a[i]['index']==i and a[i]['id']==ref[i]['id']==people[i]['id']
                records[i][m]=one(people[i],ev[i*199:(i+1)*199],it,y,m,a[i],fn,ref[i])
            print(m,len(te),sum(x[m]['states'] for x in records.values()),flush=True)
        totals.extend(records.values())
    totals.sort(key=lambda x:x['index'])
    if mode=='full':assert [v['index'] for v in totals]==list(range(700))
    lines(out/'gradients.jsonl',audits)
    lines(out/'predictions.jsonl',totals)
    write(out/'checks.json',dict(mode=mode,n=len(totals),tests=s['tests'],sha=sha(out/'predictions.jsonl'),api=0))
