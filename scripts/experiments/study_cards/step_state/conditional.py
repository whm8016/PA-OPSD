"""Can we locate errors within a learner's simultaneous set of items? Score only, never fit."""
from collections import defaultdict,Counter
from itertools import groupby,combinations
from math import lgamma
import numpy as np
from scipy.special import logsumexp,logit
from .results import groups
from .metrics import means,group
from .stream import full_data,COL
from .io import rows,lines,read,write,sha,use
from . import SEED

def loss(z,wrong):
    # z: [items, models], wrong: bool[items]. Exact conditional set log score.
    m,a=z.shape;k=int(wrong.sum())
    assert 0<k<m
    if k>m-k:
        z=-z;wrong=~wrong;k=m-k
    d=np.full((k+1,a),-np.inf);d[0]=0.
    for row in z:
        d[1:]=np.logaddexp(d[1:],d[:-1]+row)
    return d[-1]-z[wrong].sum(0)

def test_formula():
    rng=np.random.default_rng(1218)
    worst=0.;shift=0.
    for n in range(2,11):
        for k in range(1,n):
            z=rng.normal(0,4,(n,12))
            y=np.arange(n)<k
            a=loss(z,y)
            b=logsumexp(np.asarray([z[list(x)].sum(0) for x in combinations(range(n),k)]),axis=0)-z[:k].sum(0)
            worst=max(worst,abs(a-b).max())
            shift=max(shift,abs(a-loss(z+rng.normal(0,90,(1,12)),y)).max())
    assert worst<1e-10 and shift<1e-10
    return dict(reference=float(worst),invariant=float(shift))

def previous(ev,y):
    prev={}
    for u,g in groupby(ev,lambda x:x['u']):
        last=None
        for t,events in groupby(g,lambda x:x['t']):
            vals=[int(y[x['i']]) for x in events]
            prev[u,t]=last
            last=int(min(vals)==0)
    return prev

def positions(data,prior,arms):
    seq=defaultdict(list)
    for e in data:seq[e['u'],e['t']].append(e)
    records=[];dup=0;alone=0
    for (u,t),batch in sorted(seq.items()):
        unique={e['q']:e for e in reversed(batch)}
        g=list(unique.values());dup+=len(batch)-len(g)
        if len(g)<2:alone+=1;continue
        z=-logit(np.array([[r['p'][k] for k in arms] for r in g]))
        assert np.isfinite(z).all() and len(set(x['fold'] for x in g))==1
        y=np.array([e['y']==0 for e in g])
        best=z.max(0)==z
        hit=(best*y[:,None]).sum(0)/best.sum(0)
        n=len(g);k=int(y.sum())
        def fmt(v):return dict(zip(arms,v.tolist()))
        a=loss(z,y) if 0<k<n else None
        d=dict(u=u,t=t,i=[e['i'] for e in g],qs=[e['q'] for e in g],c=sorted(set(e['cluster'] for e in g)),
               n=n,k=k,previous=prior[u,t],hit=fmt(hit),conditional=fmt(a) if a is not None else None,
               uniform=lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1))
        records.append(d)
    return records,dict(total=len(seq),duplicates=dup,single=alone,all_correct=sum(x['k']==0 for x in records),
                    all_wrong=sum(x['n']==x['k'] for x in records))

def evaluate(grouped,key,contrasts,seed=SEED,B=5000):
    a=[r for r in grouped if r[key] is not None]
    names=list(a[0][key])
    u=group([r['u'] for r in a])
    cluster=defaultdict(list)
    for j,r in enumerate(a):
        for c in r['c']:cluster[c].append(j)
    W=np.array([[x[key][k] for k in names] for x in a])
    base=np.array([x['uniform'] if key=='conditional' else x['k']/x['n'] for x in a])
    U=means(W,u)
    ref=float(means(base[:,None],u).mean())
    xbar=U.mean(0)
    rng=np.random.default_rng(seed)
    n=len(U);cnt=len(a)
    raw=rng.multinomial(n,np.full(n,1/n),size=B)@U/n
    grad={}
    total=np.bincount(u)
    # Delete entire batches where that question cluster is present. Drop users with no more eligible batch.
    leave=[]
    for c,ii in cluster.items():
        who,idx=np.unique(u[ii],return_inverse=True)
        deleted=np.bincount(idx);k=total[who]-deleted
        s=U[who]*total[who,None]-np.array([np.bincount(idx,v) for v in W[ii].T]).T
        remain=(s[k>0]/k[k>0,None]).sum(0)
        leave.append((xbar*n-U[who].sum(0)+remain)/(n-int((k==0).sum())))
    jack=np.array(leave)
    for l,r in contrasts:
        i,j=names.index(l),names.index(r)
        z=jack[:,i]-jack[:,j]
        grad[l+'-'+r]=dict(point=float(xbar[i]-xbar[j]),ci=np.quantile(raw[:,i]-raw[:,j],[.025,.975]).tolist(),
           jack=[float(z.min()),float(z.max())],wins=int(((U[:,i]-U[:,j])*(-1 if key=='conditional' else 1)>1e-10).sum()))
    return dict(people=n,batches=cnt,items=sum(x['n'] for x in a),clusters=len(cluster),
             rate=ref,mean=dict(zip(names,xbar.tolist())),delta=grad)

def run(out,folder,*extras):
    ev,y,people,it,qm=full_data(True)
    prior=previous(ev,y)
    groups0=groups(folder)
    cfg=dict(folder=folder,sanity=test_formula(),source=sha(use(folder,'predictions.jsonl')),extra={},seed=SEED)
    pairs=['J0-T','P-J0','J-P','J-Rasch','O-J','L-O','L-D','L-B','X-G','GBL-GBJ','J-raw','P-raw']
    if extras:
        for f in extras:
            other=groups(f);cfg['extra'][f]=sha(use(f,'predictions.jsonl'))
            for k,allrows in groups0.items():
                more={r['i']:r for r in other[k]}
                for x in allrows:
                    m=more[x['i']]
                    assert x['q']==m['q'] and x['y']==m['y'] and not set(x['p'])&set(m['p'])
                    x['p'].update(m['p'])
            pairs+=read(use(f,'contrasts.json'))['pairs']
    contrasts=[tuple(x.split('-')) for x in pairs]
    raw={}
    for k,data in groups0.items():
        for x in data:
            fold=x['fold'].split('_')[-1]
            if fold not in raw:
                raw[fold]=np.load(use('external01' if fold=='5' else 'stream01',f'fold{fold}.npz'))['features'][:,COL.index('peer')].copy()
            x['p']['raw']=raw[fold][x['i']]
        arms=list(data[0]['p'])
        a,info=positions(data,prior,arms)
        lines(out/(k+'_samples.jsonl'),a)
        for mode,key,sub in [('conditional','conditional',a),('risk','hit',a),('after_error','hit',[x for x in a if x['previous']])]:
            info[mode]=evaluate(sub,key,contrasts)
        write(out/(k+'.json'),info)
        print(k,len(a),info['conditional']['batches'],[round(info[q]['delta']['L-O']['point'],6) for q in ('conditional','risk','after_error')],flush=True)
    write(out/'checks.json',cfg)
