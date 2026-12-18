"""Equal-student simultaneous-item ranking. A logit, not a probability readout."""
from common import *
from augment import Augment,Precise,settings,LOC,ADD,find_dupes,sp,expit
from estimates import ranks,index
from sklearn.linear_model import LogisticRegression
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
ARMS=('rank',)+LOC
def pair_rows(uid,stamp,y):
    blocks=np.lexsort((stamp,uid))
    left=[];right=[];weights=[];size=0;batches=0
    for _,vs in groupby(blocks,key=lambda i:(uid[i],stamp[i])):
        a=np.array(list(vs));bad=a[y[a]==1];good=a[y[a]==0]
        if not len(bad)*len(good):continue
        left.extend(np.repeat(bad,len(good)));right.extend(np.tile(good,len(bad)))
        w=len(a)/(len(bad)*len(good))
        weights.extend([w]*(len(bad)*len(good)));size+=len(a);batches+=1
    l=np.array(left);r=np.array(right)
    u=index(uid[l]);w=np.array(weights)
    w=w/np.bincount(u,w)[u]*size/(1+u.max())
    assert np.allclose(np.bincount(u,w),size/(1+u.max()))
    assert np.all((uid[l]==uid[r])&(stamp[l]==stamp[r])&(y[l]==1)&(y[r]==0))
    return l,r,w,dict(people=1+u.max(),mixed_batches=batches,mixed_events=size,pairs=len(l))
def solve(D,w,smoke):
    X=sp.vstack([D,-D],format='csr');y=np.r_[np.ones(len(w)),np.zeros(len(w))];wt=np.tile(w*.5,2)
    lr=LogisticRegression(fit_intercept=False,solver='lbfgs',C=1.,max_iter=650,tol=1e-8)
    lr.fit(X,y,sample_weight=wt)
    a=lr.coef_.ravel()
    d=D@a
    def value(x):return (w@np.logaddexp(0.,-(D@x))+.5*(x@x))/w.sum()
    grad=(D.T@(-w*expit(-d))+a)/w.sum()
    gradient=(X.T@(wt*(expit(X@a)-y))+a)/w.sum()
    assert np.max(abs(grad-gradient))<1e-10
    err=0.
    if smoke:
        rng=np.random.default_rng(SEED)
        x=rng.normal(scale=.07,size=len(a));g=(D.T@(-w*expit(-(D@x)))+x)/w.sum()
        for i in range(8):
            h=rng.normal(size=len(a));h=h/np.linalg.norm(h)
            err=max(err,abs(g@h-(value(x+1e-5*h)-value(x-1e-5*h))/2.e-5))
        assert err<1e-8
    meta=dict(loss0=np.log(2.),loss=value(a),steps=int(lr.n_iter_[0]),change=np.linalg.norm(a),
              gradient=max(abs(grad)),finite_diff=err,features=len(a),start=max(abs(D.T@w))*.5/w.sum())
    assert meta['start']>0 and meta['gradient']<1.e-5 and 0<meta['steps']<650 and meta['change']>0 and meta['loss']<np.log(2)
    return a,meta
def worker(args):
    out,f,small=args
    p=Precise();fit,test=p.masks(f)
    d=Augment(p,f)
    result=[];ids=[];checks=[]
    for month in MONTHS[:1] if small else MONTHS:
        m=np.datetime64(month,'M').astype(int)
        tr=p.i[fit&p.observed&(p.month<m)];te=p.i[test&p.A&(p.month==m)]
        if small:
            tr=tr[p.u[tr]<=110];te=te[:500]
        assert not set(p.u[tr])&set(p.u[te]) and p.t[tr].max()<p.t[te].min()
        y=1-p.y[tr]
        l,r,w,counts=pair_rows(p.u[tr],p.t[tr],y)
        M,sc,cols,group=d.design(tr,te,True)
        diff=(M[l]-M[r]).tocsr()
        if small:
            left,right=ranks(index(p.u[tr]),y);eq=p.t[tr[left]]==p.t[tr[right]]
            assert set(zip(left[eq],right[eq]))==set(zip(l,r))
        meta={};pr={};flags={}
        param=dict(mean=sc.mean_,scale=sc.scale_,names=np.array(cols))
        for k in ARMS:
            ix=d.select(k,group,True)
            keep,removed=find_dupes(diff[:,ix],[cols[j] for j in ix])
            ix=ix[keep];z=diff[:,ix]
            a,c=solve(z,w,small)
            param[k+'_ids']=ix;param[k+'_coef']=a
            meta[k]=dict(**c,removed=removed)
            pred=M[len(tr):,ix]@a
            pr[k]=pred
            # Ranking models have a common zero intercept and are read in full, without row-level model switches.
            if k=='rank':continue
            for mode in ADD:
                name=k+'_'+mode
                pr[name],flags[name],(ids1,alt)=d.replace(k,mode,te,sc,ix,a,pred,pred,True)
                if small:
                    v=M[len(tr):,ix].toarray()
                    v[:,ids1]=alt
                    assert np.max(abs(v@a-pr[name]))<1e-11
        prefix=out/f'{f}_{month}'
        np.savez_compressed(str(prefix)+'_weights.npz',**param)
        np.savez_compressed(str(prefix)+'_samples.npz',tr=tr,te=te,L=tr[l],R=tr[r],weight=w)
        checks.append(dict(fold=f,month=month,models=meta,**counts))
        ids.append(te);result.append(dict(**pr,**{'flag_'+k:v for k,v in flags.items()}))
        print(f,month,counts,flush=True)
    i=np.concatenate(ids);a=np.argsort(i);i=i[a]
    if not small:assert np.array_equal(i,p.i[test&p.A])
    pack={k:np.concatenate([b[k] for b in result])[a] for k in result[0]}
    np.savez_compressed(out/f'{f}_scores.npz',i=i,peer=d.peer[i],y=1-p.y[i],**pack)
    np.savez_compressed(out/f'{f}_donors.npz',i=i,**{k:v[i] for k,v in d.who.items()})
    lines(out/f'{f}_checks.jsonl',checks)
    gs=[v for j in checks for v in j['models'].values()]
    return dict(fold=f,n=len(i),fits=len(gs),finite_diff=max(v['finite_diff'] for v in gs),
                max_gradient=max(v['gradient'] for v in gs),min_delta=min(v['change'] for v in gs))
def run(out,mode='smoke',smoke=''):
    assert mode in ('smoke','full')
    small=mode=='smoke';b=settings()
    spec=dict(file=sha(HERE/'pairfit.py'),aug=b,arms=list(ARMS),scale=1.,mirror=True,weight='equal person, batch mass by number of initial attempts',intercept=0)
    sign(out,[source(b[k])/'status.json' for k in ('edges','items','features','donors')]+[DOC/'数学配对与错题定位约定.md'])
    save(out/'settings.json',spec)
    if small:items=[worker((out,5,True))]
    else:
        assert read(source(smoke)/'settings.json')==spec and read(source(smoke)/'verified.json')['smoke']
        with ProcessPoolExecutor(2) as pool:items=list(pool.map(worker,[(out,f,False) for f in range(6)]))
    info=dict(smoke=small,models=sum(v['fits'] for v in items),n=sum(v['n'] for v in items),
              max_gradient=max(v['max_gradient'] for v in items),min_change=min(v['min_delta'] for v in items),detail=items)
    save(out/'verified.json',info);print(info['models'],info['min_change'],info['max_gradient'])
