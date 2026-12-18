"""Same-batch paired ranking with reweighting of both item endpoints and learners."""
from common import *
from pairfit import ARMS,LOC,ADD
from estimates import avg,bounds,index,holm
from components import compute
from score import load,rates
from panel import Panel
from scipy.special import expit,logit
from numba import njit
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
@njit(cache=False)
def cross(D,uid,first,second,person,cluster):
    B,U=person.shape;K=D.shape[1]
    res=np.zeros((B,2,K));sums=np.zeros(K)
    idx=np.zeros(U+1,dtype=np.int64)
    for u in uid:idx[u+1]+=1
    for i in range(U):idx[i+1]+=idx[i]
    for b in range(B):
        na=0;nb=0
        for u in range(U):
            sums[:]=0.;weight=0
            for j in range(idx[u],idx[u+1]):
                w=cluster[b,first[j]]*cluster[b,second[j]]
                if w==0:continue
                weight+=w
                for t in range(K):sums[t]+=D[j,t]*w
            if weight==0:continue
            h=person[b,u]
            na+=1;nb+=h
            for t in range(K):
                res[b,0,t]+=sums[t]/weight
                res[b,1,t]+=sums[t]*h/weight
        for t in range(K):
            res[b,0,t]=res[b,0,t]/na if na else np.nan
            res[b,1,t]=res[b,1,t]/nb if nb else np.nan
    return res
def resample(D,u,c0,c1,B,seed=SEED,verify=False):
    assert len(D) and (np.diff(u)>=0).all()
    uid=index(u);f,h=np.split(index(np.r_[c0,c1]),2)
    n=int(uid.max())+1;c=int(max(f.max(),h.max()))+1
    rng=np.random.default_rng(seed)
    P=rng.multinomial(n,np.ones(n)/n,size=B).astype(np.int16)
    C=rng.multinomial(c,np.ones(c)/c,size=B).astype(np.int16)
    boot=cross(np.ascontiguousarray(D),uid,f,h,P,C)
    if verify:
        for k in range(B):
            w=C[k,f]*C[k,h]
            valid=[];cnt=[]
            for j in range(n):
                mask=uid==j
                if w[mask].sum():
                    valid.append(np.average(D[mask],weights=w[mask],axis=0));cnt.append(P[k,j])
            for k0,stat in enumerate((np.ones(len(cnt)),cnt)):
                direct=np.average(valid,weights=stat,axis=0) if sum(stat) else np.full(D.shape[1],np.nan)
                assert np.allclose(direct,boot[k,k0],rtol=0,atol=1e-12,equal_nan=True)
    v=avg(D,uid)
    return v.mean(0),P.astype(float)@v/n,boot
def tests(out):
    rng=np.random.default_rng(20261218);checks=[]
    for U,K in [(2,2),(6,8),(20,37)]:
        u=np.repeat(np.arange(U),rng.integers(1,15,size=U));n=len(u)
        a,b=rng.integers(K,size=(2,n));D=rng.normal(size=(n,8))
        point,x,y=resample(D,u,a,b,160,verify=True)
        p=[D[u==j].mean(0) for j in range(U)]
        assert np.max(abs(point-np.mean(p,0)))<1e-12
        checks.append(dict(people=U,pairs=n,draws=160,repeated_cluster=int((a==b).sum())))
    save(out/'verified.json',dict(verified=True,draws=sum(x['draws'] for x in checks),data=checks))
    print(checks)
def endpoints(u,t,y):
    # Ascending eligible users. All possible error-correct pairs at exactly the same wall-clock time.
    g=defaultdict(list)
    for i in range(len(y)):g[u[i],t[i]].append(i)
    r=[];s=[]
    for k in sorted(g):
        ids=g[k]
        for i in ids:
            if y[i]:
                for j in ids:
                    if not y[j]:r.append(i);s.append(j)
    return np.array(r),np.array(s)
def analyse(u,c,h,t,y,logits,l,r,cmp,B):
    keys=['-'.join(pair) for pair in cmp]
    assert len(keys)==len(set(keys))
    gap={k:v[l]-v[r] for k,v in logits.items()}
    weights=dict(auc={k:(v>0).astype(float)+.5*(v==0) for k,v in gap.items()},
                 pairloss={k:np.logaddexp(0.,-v) for k,v in gap.items()})
    v=np.column_stack([z[a]-z[b] for z in weights.values() for a,b in cmp])
    vals=resample(v,u[l],c[l],c[r],B)
    agg=dict(people=len(set(u[l])),pairs=len(l),rows=len(set(np.r_[l,r])),clusters=len(set(np.r_[c[l],c[r]])),draws=B)
    uid=index(u[l])
    for j,(metric,z) in enumerate(weights.items()):
        ids=slice(j*len(keys),(j+1)*len(keys))
        a=bounds(*(q[...,ids] for q in vals),keys)
        holm(a,[k+'-rank' for k in ('path','operation','same_condition_role','joint')])
        levels={k:float(np.mean(np.bincount(uid,w)/np.bincount(uid))) for k,w in z.items()}
        for m,n in cmp:assert abs(levels[m]-levels[n]-a[m+'-'+n]['point'])<1e-11
        agg[metric]=dict(levels=levels,ci=a)
    return agg

def worker(args):
    out,src,sp,B,augmented=args
    p=Panel()
    tr=sp=='train';fs=range(5) if tr else [5]
    v,pred,_=load(p,source('ms_train01' if tr else 'ms_ext01'),'A',sp)
    i=v['i'];u=v['u'];y=v['y'];h=v['peer'];c=v['cluster'];t=v['t']
    parts=defaultdict(list)
    for f in fs:
        with np.load(src/f'{f}_scores.npz') as z:
            for k in z.files:parts[k].append(z[k])
        for m in MONTHS:
            with np.load(src/f'{f}_{m}_samples.npz') as a:
                fit,test=p.masks(f);mon=np.datetime64(m,'M').astype(int)
                assert np.array_equal(a['tr'],p.i[fit&p.observed&(p.month<mon)])
                assert np.array_equal(a['te'],p.i[test&p.A&(p.month==mon)])
                l,r=a['L'],a['R']
                assert np.all((p.u[l]==p.u[r])&(p.t[l]==p.t[r])&(p.y[l]==0)&(p.y[r]==1))
                assert np.isin(l,a['tr']).all() and np.isin(r,a['tr']).all()
    x=np.concatenate(parts.pop('i'));idx=np.argsort(x)
    idx=idx[np.isin(x[idx],i)];assert np.array_equal(x[idx],i)
    q={k:np.concatenate(vv)[idx] for k,vv in parts.items()}
    assert np.array_equal(q.pop('y'),y) and np.array_equal(q.pop('peer'),h)
    masks={k[5:]:q.pop(k) for k in list(q) if k.startswith('flag_')}
    q.update({'BCE_'+k:logit(pred[k]) for k in ('opportunity','total','legacy','path')})
    with np.load(source(augmented)/f'{sp}_samples.npz') as a:
        assert np.array_equal(a['i'],i)
        for k in ('exposure','joint'):q['BCE_'+k]=logit(a[k])
    with np.load(source('seqscore01')/f'{sp}_samples.npz') as a:
        assert np.array_equal(a['i'],i)
        for k in ('plain','akt','semantic','fusion'):q['NN_'+k]=logit(a[k])
    comp=[(k,'rank') for k in LOC]+[(k,k+'_'+mode) for k in LOC for mode in ADD]
    pairs=[('rank','BCE_total'),('rank','BCE_legacy'),('joint','BCE_joint'),('path','BCE_path'),
           ('BCE_total','BCE_opportunity'),('BCE_joint','BCE_exposure'),('BCE_legacy','BCE_total'),
           ('NN_semantic','NN_akt'),('NN_fusion','NN_semantic'),('NN_akt','NN_plain'),('NN_semantic','BCE_total')]
    comp+=pairs
    L,R=endpoints(u,t,y)
    assert np.all((u[L]==u[R])&(y[L]==1)&(y[R]==0)&(t[L]==t[R]))
    np.savez_compressed(out/f'{sp}_samples.npz',i=i,u=u,t=t,c=c,y=y,h=h,left=L,right=R,**q)
    a=read(source('ms_score01')/f'A_{sp}.json')
    for style,mask in [('all',np.ones(len(L),bool)),('close',abs(h[L]-h[R])<=.05)]:
        l,r=L[mask],R[mask]
        report=analyse(u,c,h,t,y,q,l,r,comp,B)
        ref=a['same_time' if style=='all' else 'tied_close']
        assert ref['pairs']==report['pairs'] and ref['people']==report['people']
        for k in ('legacy','total','opportunity','path'):
            assert abs(ref['auc'][k]-report['auc']['levels']['BCE_'+k])<1.e-12
        z=np.unique(np.r_[l,r])
        report['rates']=rates({k:v[z] for k,v in masks.items()},u[z])
        save(out/f'{sp}_{style}.json',report)
    # Locations are invariant to any shared log-odds shift. The fitted rank scores are uncalibrated.
    short=[(k,'rank') for k in LOC]+pairs
    pr={k:expit(q[k]) for k in sorted({k for v in short for k in v})}
    raw=compute(u,t,c,y,pr,short,True,B)
    loc={k:v['location'] for k,v in raw['levels'].items()}
    summary=dict(n=raw['n'],mixed=raw['mixed'],people=raw['people'],location=loc,
                 ci={k:v['location'] for k,v in raw['contrasts'].items()})
    save(out/f'{sp}_location.json',summary)
    zz=read(out/f'{sp}_all.json')
    return sp,dict(people=zz['people'],pairs=zz['pairs'],auc={k:zz['auc']['levels'][k] for k in [*ARMS,'BCE_total']},location=loc)
def run(out,mode='check',src='rank_fit01',check='rank_check02',draws='5000',augmented='structure_score02'):
    if mode=='check':
        tests(out);return
    assert mode=='full' and read(source(check)/'verified.json')['verified']
    assert not read(source(src)/'verified.json')['smoke']
    checkfile(HERE/'pairscore.py',read(source(check)/'config.json')['code']['pairscore.py'])
    checkfile(HERE/'components.py',read(source('part_check01')/'config.json')['code']['components.py'])
    sign(out,[source(x)/'status.json' for x in (src,check,'ms_score01','ms_train01','ms_ext01',augmented,'seqscore01','part_check01')])
    with ProcessPoolExecutor(2) as pool:
        results=dict(pool.map(worker,[(out,source(src),sp,int(draws),augmented) for sp in ('stage','dev','train')]))
    save(out/'summary.json',results)
    for k,v in results.items():print(k,v['people'],v['auc'])
