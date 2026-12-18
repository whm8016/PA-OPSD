"""Poisson binomial count and conditional allocation losses from saved predictions only."""
from common import *
from numba import njit
from itertools import product
from scipy.special import expit,logit,logsumexp
from estimates import index

@njit(cache=False)
def loss_rows(y,logp,logq,starts,ends,cl,drop):
    # p and q here are event probabilities for miss / correct.
    n=len(starts);k=logp.shape[1];m=(ends-starts).max()
    parts=np.zeros((n,3,k));nz=np.zeros(n,np.int64)
    buf=np.full(m+1,-np.inf)
    for a in range(n):
        for z in range(k):
            buf[1:]=-np.inf;buf[0]=0.
            bad=0;seen=0;ll=0.
            for i in range(starts[a],ends[a]):
                if cl[i]==drop[a]:continue
                seen+=1
                if y[i]:bad+=1;ll-=logp[i,z]
                else:ll-=logq[i,z]
                for t in range(seen,0,-1):
                    buf[t]=np.logaddexp(buf[t]+logq[i,z],buf[t-1]+logp[i,z])
                buf[0]+=logq[i,z]
            nz[a]=seen
            parts[a,0,z]=ll
            parts[a,1,z]=-buf[bad]
            parts[a,2,z]=ll+buf[bad] if 0<bad<seen else 0.
    return parts,nz

def test():
    rng=np.random.default_rng(521)
    cases=[];worst=0.
    for m in range(1,10):
        counts=0
        for b in range(16):
            p=rng.uniform(.0001,.9999,(m,3))
            y=rng.binomial(1,.4,m)
            common=rng.normal(size=(1,3))
            cl=np.arange(m)%3
            idx=rng.permutation(m)
            def parts(x,ix,drop=-1):
                return loss_rows(y[ix],np.log(x[ix]),np.log1p(-x[ix]),np.array([0]),np.array([m]),cl[ix],np.array([drop]))[0][0]
            for d in (-1,0):
                z=parts(p,idx,d)
                ix=np.flatnonzero(cl!=d)
                vals=p[ix];labels=y[ix]
                direct=-np.log(np.where(labels[:,None],vals,1-vals)).sum(0)
                total=np.zeros(3)
                for vector in product((0,1),repeat=len(ix)):
                    if sum(vector)!=labels.sum():continue
                    prob=np.where(np.array(vector)[:,None],vals,1-vals)
                    total+=prob.prod(0);counts+=1
                loss=-np.log(total);manual=np.stack([direct,loss,direct-loss])
                rev=parts(p,idx[::-1],d);shift=parts(expit(logit(p)+common),idx,d)
                e=max(np.max(abs(z-manual)),np.max(abs(z-rev)),np.max(abs(z[2]-shift[2])))
                worst=max(e,worst)
        cases.append(dict(size=m,enumerated=counts))
    assert worst<1.e-9
    return dict(verified=True,max_error=worst,cases=cases,groups=9*16*2)

def run(out):
    result=test()
    save(out/'verified.json',result)
    lines(out/'samples.jsonl',result['cases']);print(result['groups'],result['max_error'])

def compute(u,t,cl,y,prob,contrasts,filter_mixed=False,B=5000):
    # Dataset for this analysis consists only of preserved evaluation observations.
    cols=list(prob);array=np.column_stack(list(prob.values()))
    keys=[a+'-'+b for a,b in contrasts]
    x=[cols.index(a) for a,b in contrasts];w=[cols.index(b) for a,b in contrasts]
    perm=np.lexsort((t,u))
    u=u[perm];t=t[perm];cl=cl[perm];y=y[perm];array=array[perm]
    def group(u,t,y):
        g=np.flatnonzero(np.r_[True,(u[1:]!=u[:-1])|(t[1:]!=t[:-1])])
        h=np.r_[g[1:],len(u)]
        k=np.add.reduceat(y,g)
        mixed=(k>0)&(k<h-g)
        return g,h,mixed
    g,h,mixed=group(u,t,y)
    if filter_mixed:
        valid=np.repeat(mixed,h-g)
        y=y[valid];array=array[valid];cl=cl[valid];t=t[valid];u=u[valid]
        g,h,mixed=group(u,t,y);assert mixed.all()
    uid=index(u);ci=index(cl)
    n=int(uid.max()+1);batches=len(g)
    lp=np.ascontiguousarray(np.log(array));lq=np.ascontiguousarray(np.log1p(-array))
    part,count=loss_rows(y,lp,lq,g,h,ci,np.full(len(g),-1))
    assert np.array_equal(h-g,count) and np.all(part>=-1.e-9)
    assert np.max(abs(part[:,0]-part[:,1]-part[:,2]))<1.e-9
    assert np.allclose(np.add.reduceat(-np.where(y[:,None],lp,lq),g,axis=0),part[:,0],atol=1e-12,rtol=0)
    size=np.bincount(uid)
    agg=np.add.reduceat(part,np.flatnonzero(np.r_[True,uid[g][1:]!=uid[g][:-1]]),axis=0)
    individual=agg/size[:,None,None]
    diff=individual[:,:,x]-individual[:,:,w]
    point=individual.mean(0)
    user_boot=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=B)
    boot=(user_boot@diff.reshape(n,-1)/n).reshape(B,3,-1)
    # Recompute only batches touched by each cluster deletion. Keep the original mixed cohort when thinning.
    gd=np.repeat(np.arange(batches),h-g)
    _,left=np.unique(gd.astype(np.int64)*(int(ci.max())+1)+ci,return_index=True)
    groupid=gd[left];drop=ci[left]
    thinner,sz=loss_rows(y,lp,lq,g[groupid],h[groupid],ci,drop)
    pair_id=drop.astype(np.int64)*n+uid[g[groupid]]
    order=np.argsort(pair_id)
    pair,cut=np.unique(pair_id[order],return_index=True)
    people=pair%n;clusters=pair//n
    delta=np.add.reduceat((thinner-part[groupid])[order],cut,axis=0)
    removed=np.add.reduceat((count[groupid]-sz)[order],cut)
    newsize=size[people]-removed
    assert np.all(newsize>=0)
    changes=(agg[people]+delta)/np.maximum(newsize,1)[:,None,None]-individual[people]
    for j in np.flatnonzero(newsize==0):changes[j]=-individual[people[j]]
    idx=np.flatnonzero(np.r_[True,clusters[1:]!=clusters[:-1]])
    denom=n-np.add.reduceat((newsize==0).astype(int),idx)
    jk=(individual.sum(0)+np.add.reduceat(changes,idx,axis=0))/denom[:,None,None]
    jkd=jk[:,:,x]-jk[:,:,w]
    out={}
    for j,k in enumerate(keys):
        group={}
        for a,z in enumerate(('total','count','location')):
            f=diff[:,a,j]
            group[z]=dict(estimate=float(f.mean()),student_interval=np.quantile(boot[:,a,j],[.025,.975]),
                leave_cluster_min=float(jkd[:,a,j].min()),leave_cluster_max=float(jkd[:,a,j].max()),
                people_better=int((f< -1.e-10).sum()),people_worse=int((f>1.e-10).sum()))
        out[k]=group
    data=dict(n=len(y),people=n,clusters=len(denom),batches=batches,mixed=int(mixed.sum()),mixed_events=int(count[mixed].sum()),
        levels={k:dict(zip(('total','count','location'),point[:,i])) for i,k in enumerate(cols)},contrasts=out)
    return data
