"""Learning from which item was missed at a given total, with exact conditional redraws."""
from itertools import groupby,combinations
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import logsumexp
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from .io import sha,read,write,rows,lines,use
from .stream import full_data,day,COL,L,idx,grams
from .wide import category,lr,SETS
from . import SEED,DIR

def conditional(p,k,rng,count=5):
    # Bernoulli marginal probabilities conditional on a fixed total, plus exact i.i.d. redraws.
    n=len(p)
    assert 0<k<n and (p>0).all() and (p<1).all()
    z=np.log(p)-np.log1p(-p)
    a=np.full((n+1,k+1),-np.inf);b=a.copy()
    a[:,0]=b[:,0]=0.
    for j in range(n):
        a[j+1,1:]=np.logaddexp(a[j,1:],z[j]+a[j,:k])
        b[n-j-1,1:]=np.logaddexp(b[n-j,1:],z[n-j-1]+b[n-j,:k])
    prob=np.exp(z+np.logaddexp.reduce(a[:n,:k]+b[1:,:k][:,::-1],axis=1)-a[n,k])
    remain=np.full(count,k)
    draws=np.zeros((count,n),np.int8)
    noise=rng.random((n,count))
    for i in range(n-1,-1,-1):
        feasible=remain>0
        j=remain[feasible]
        take=noise[i,feasible]<np.exp(z[i]+a[i,j-1]-a[i+1,j])
        draws[feasible,i]=take | (i+1==j)
        remain-=draws[:,i]
    assert abs(prob.sum()-k)<1.e-7 and not remain.any() and (prob<=1.+1e-10).all()
    return prob,draws

def sanity():
    rng=np.random.default_rng(SEED);mx=mx2=0.
    for n in range(2,10):
        p=rng.uniform(.01,.99,n)
        for k in range(1,n):
            prob,draws=conditional(p,k,rng,12000)
            lookup=np.eye(n)[list(combinations(range(n),k))].sum(1)
            a=lookup@(np.log(p)-np.log1p(-p))
            exact=np.exp(a-logsumexp(a))@lookup
            mx=max(mx,float(abs(exact-prob).max()))
            mx2=max(mx2,float(abs(draws.mean(0)-prob).max()))
    assert mx<1.e-10 and mx2<.03
    return dict(max_exact=mx,max_MC=mx2)

def encode(it,qm):
    tags={q:set(row['tags']) for q,row in it.items()}
    text={q:grams(row['body']) for q,row in it.items()}
    from functools import lru_cache
    @lru_cache(maxsize=400000)
    def sim(i,j):
        ti,tj=tags[i],tags[j];gi,gj=text[i],text[j];x,y=it[i],it[j]
        return (x['tags'][-1]==y['tags'][-1],len(ti&tj)/len(ti|tj),len(gi&gj)/max(len(gi|gj),1),
                x['cluster']==y['cluster'],x['kind']==y['kind'],
                i in qm and j in qm and qm[i]['operation']==qm[j]['operation'])
    return sim

def person(first,p,y,sim,seed):
    groups=[list(g) for _,g in groupby(first,lambda x:x['t'])]
    w=np.zeros((len(first),2,6));R=np.zeros((len(first),6,2,6))
    obs=[r['i'] for r in first];t=np.array([day(r['t']) for r in first]);start=0
    support=0;active=0;last=np.full(len(first),-1,dtype=np.int64)
    for g in groups:
        ids=np.array([r['i'] for r in g])
        m=len(g);end=start+m
        k=int(y[ids].sum())
        if 0<k<m and end<len(first):
            assert t[end]>t[start] and (t[end:]>t[start]).all()
            # Independent stream per earlier batch: toggling one batch cannot change the noise for another.
            a,b=conditional(p[ids],k,np.random.default_rng([seed,first[0]['u'],int(ids.min())]))
            errors=np.vstack((y[ids],b))-a[None,:]
            assert np.max(np.abs(errors.sum(1)))<1.e-6
            sims=np.array([[sim(r['q'],o['q']) for o in g] for r in first[end:]],dtype=float)
            var=np.ptp(sims,axis=1)
            x=sims-sims.mean(1,keepdims=True)
            wt=np.stack((np.ones(len(t)-end),np.exp(-(t[end:]-t[start])/30.)),1)
            w[end:]+=var[:,None,:]*wt[:,:,None]
            v=np.einsum('nkd,ak->nad',x,errors)
            R[end:]+=v[:,:,None,:]*wt[:,None,:,None]
            support+=1;active+=int(np.any(var>0))
            last[end:]=ids[-1]
        start=end
    return obs,np.log1p(w.reshape(len(first),12)),(R/(3.+w[:,None])).reshape(len(first),6,12),last,support,active

def create(ev,y,it,qm,F):
    W=np.zeros((len(y),12));R=np.zeros((len(y),6,12));last=np.full(len(y),-1,dtype=np.int64)
    p=F[:,COL.index('peer')]
    sim=encode(it,qm);n=0;active=0
    for u,items in groupby(ev,lambda r:r['u']):
        first=[r for r in items if r['first']]
        if not first:continue
        ids,w,z,prev,a,b=person(first,p,y,sim,SEED)
        W[ids]=w;R[ids]=z;last[ids]=prev;n+=a;active+=b
    assert all(j==-1 or (e['u']==ev[j]['u'] and e['t']>ev[j]['t']) for e,j in zip(ev,last))
    return W,R,last,dict(used=n,variable=active,n=int(np.sum(W.max(1)>0)),coverage=(W>0).sum(0).tolist())

def worker(args):
    folder,path,stream,cell,smoke=args
    fold=cell['fold']
    ev,y,people,it,qm=full_data(fold==5)
    y=np.asarray(y)
    leaf,major,_=category(it,qm,ev)
    F=np.load(use(stream,f'fold{fold}.npz'),allow_pickle=False)['features']
    W,R,last,meta=create(ev,y,it,qm,F)
    np.savez_compressed(path/f'links{fold}.npz',W=W,R=R,last=last)
    indices=idx(SETS['L']);check=idx(L);pred=[];logs=[]
    for c in rows(use(folder,f'splits{fold}.jsonl'))[:1 if smoke else None]:
        tr=np.array(c['train']);te=np.array(c['test'])
        dv=DictVectorizer()
        fun=lambda ids:({'m='+major[i]:.15,'l='+leaf[i]:.15} for i in ids)
        tag=[dv.fit_transform(fun(tr)),dv.transform(fun(te))]
        ss=StandardScaler().fit(F[tr]);sw=StandardScaler().fit(W[tr])
        base=[];aux=[]
        for ii,a in zip([tr,te],tag,strict=True):
            z=.1*ss.transform(F[ii]);z[:,check]=.5*F[ii][:,check]
            base.append(hstack((a,z[:,indices]),format='csr'))
            aux.append(.1*sw.transform(W[ii]))
        g={};score={}
        for lab,select in [('C',list(range(12))),('U',[j for j in range(12) if j%6!=5])]:
            mat=[hstack((b,w[:,select]),format='csr') for b,w in zip(base,aux)]
            direct=[hstack((b,.5*R[ids,0][:,select]),format='csr') for b,ids in zip(mat,[tr,te])]
            if lab=='C':
                _,score['L'],g['L']=lr(base[0],y[tr],base[1])
            _,score[lab+'0'],g[lab+'0']=lr(mat[0],y[tr],mat[1])
            fit,score[lab+'1'],g[lab+'1']=lr(direct[0],y[tr],direct[1])
            for j in range(1,6):
                val=hstack((mat[1],.5*R[te,j][:,select]),format='csr')
                score[lab+'r'+str(j)]=fit.predict_proba(val)[:,1]
        logs.append(dict(fold=c['fold'],grad=g))
        for j,i in enumerate(te):
            pred.append(dict(i=int(i),var=W[i].tolist(),p={k:float(z[j]) for k,z in score.items()}))
        print(c['fold'],len(pred),meta['n'],flush=True)
    write(path/f'checks{fold}.json',meta)
    lines(path/f'fit{fold}.jsonl',logs)
    return pred

def run(out,mode,source,stream,smoke=None):
    cfg=dict(file=sha(DIR/'allocation.py'),version=sha(use(stream,'settings.json')),sanity=sanity(),seed=SEED)
    write(out/'settings.json',cfg)
    cells=rows(use(source,'samples.jsonl'))
    if mode=='smoke':cells=cells[:1]
    else:assert mode=='full' and cfg==read(use(smoke,'settings.json'))
    tasks=[(source,out,stream,c,mode=='smoke') for c in cells]
    lines(out/'samples.jsonl',cells)
    if len(cells)>1:
        with ProcessPoolExecutor(max_workers=3) as pool:pred=[x for y in pool.map(worker,tasks) for x in y]
    else:pred=worker(tasks[0])
    base={x['i']:x for x in rows(use(source,'predictions.jsonl'))}
    assembled=[]
    for x in sorted(pred,key=lambda x:x['i']):
        a=base[x['i']]
        assert abs(a['p']['L']-x['p']['L'])<1e-7
        del x['p']['L']
        assembled.append(dict(a,p=x['p'],support=x['var']))
    lines(out/'predictions.jsonl',assembled)
    write(out/'contrasts.json',dict(pairs=['C1-C0','U1-U0','C1-L']))
    print(len(assembled),cfg['sanity'])
