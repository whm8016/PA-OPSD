"""Strictly past peer counts and individual batch totals. No access to B outcomes."""
from common import *
from panel import Panel,REL,groupby
from collections import defaultdict
from math import log1p,exp
from scipy.special import expit,logit
from concurrent.futures import ProcessPoolExecutor

P=('q_n','q_rate','tag_n','tag_rate','known','frequent','q_gap','ease')
H=('prior_n','prior_batches','gap','today','past_ease','recent_ease')
A=('total','batch','last','recent3','recent15','recent40','today_acc','theta','rasch',
   'avg_r','recent_r','previous_r','today_r')
S=('choice','figure','length','digits','taglen')
X=P+H+A
def prior(p,fit,y):
    """Track exact leave-one-student-out totals. Each user has at most one first reply per q."""
    n=p.N
    z=np.zeros((n,len(P)))
    src=np.full(n,-1,np.int32)
    qc=defaultdict(int);qs=defaultdict(int);tc=defaultdict(int);ts=defaultdict(int)
    localq={};nt=defaultdict(int);yt=defaultdict(int)
    last={};second={}
    for stamp,group in groupby(p.order[p.active[p.order]],key=p.t.__getitem__):
        block=list(group)
        for i in block:
            u=p.u[i];q=p.q[i];tag=p.tag[i]
            k=(u,tag)
            tn=tc[tag]-nt[k];ty=ts[tag]-yt[k]
            own=localq.get((u,q))
            cnt=qc[q]-(own is not None);hits=qs[q]-(0 if own is None else int(y[own]))
            assert 0<=hits<=cnt and 0<=ty<=tn
            topic=(ty+8)/(tn+10)
            peer=(hits+6*topic)/(cnt+6)
            j=last.get(q,-1)
            if j>=0 and p.u[j]==u:j=second.get(q,-1)
            assert (j>=0)==(cnt>0)
            src[i]=j
            gap=log1p((stamp-p.t[j])/86400) if cnt>0 else -1.
            # Finite shrunk log-odds about the 0.8 correct-rate prior.
            ease=np.log(peer/(1-peer))-np.log(4.)
            z[i]=log1p(cnt),peer,log1p(tn),topic,cnt>0,cnt>=10,gap,ease
        for j in block:
            if not fit[j] or not p.observed[j]:continue
            u=p.u[j];q=p.q[j];tag=p.tag[j];v=int(y[j]);k=(u,tag)
            assert v in (0,1) and (u,q) not in localq
            qc[q]+=1;qs[q]+=v;tc[tag]+=1;ts[tag]+=v
            localq[u,q]=j;nt[k]+=1;yt[k]+=v
            second[q]=last.get(q,-1);last[q]=j
    i=np.flatnonzero(src>=0);j=src[i]
    assert np.all(fit[j]&p.observed[j]&(p.t[j]<p.t[i])&(p.q[j]==p.q[i])&(p.u[i]!=p.u[j]))
    return z,src

def stream(p,y,z,groups=None):
    """Propagate only batch sufficient statistics; rotation preserves every batch count."""
    x=np.zeros((p.N,len(X)),float);x[:,:len(P)]=z
    mu=np.zeros(p.N);rot=y.copy();mixed=np.zeros(p.N,bool)
    for ids in p.groups if groups is None else groups:
        a=b=0;theta=0.;past=[];today=[];lastday=-1
        for stamp,fg in groupby(ids,key=p.t.__getitem__):
            now=list(fg)
            day=stamp//86400
            if day!=lastday:today=[];lastday=day
            def mean(seq,index,prior=0.,k=1):
                return (sum(v[index] for v in seq)+k*prior)/(len(seq)+k)
            h=[log1p(a),log1p(len(past)),log1p((stamp-past[-1][0])/86400) if past else -1.,log1p(len(today)),
               mean(past,2),mean(past[-5:],2)]
            total=[(b+4)/(a+5)]+[mean(g,1,.8) for g in (past,past[-1:],past[-3:],past[-15:],past[-40:],today)]
            rs=[mean(g,3,k=3) for g in (past,past[-5:],past[-1:],today)]
            for i in now:
                mu[i]=1/(1+exp(-(1.3862943611198906+theta+z[i,7])))
                x[i,len(P):]=h+total+[theta,mu[i]]+rs
            seen=[i for i in now if p.observed[i]]
            if not seen:continue
            n=len(seen);good=sum(int(y[i]) for i in seen)
            assert 0<=good<=n
            err=good-sum(mu[i] for i in seen)
            entry=(stamp,good/n,sum(z[i,-1] for i in seen)/n,err/n)
            today.append(entry);past.append(entry)
            theta+=.36*err/((1+a/24)**.5*n**.35)
            a+=n;b+=good
            for j,i in enumerate(seen):
                rot[i]=y[seen[(j+1)%n]];mixed[i]=0<good<n
    assert np.array_equal(np.bincount(p.batches[p.observed],y[p.observed]),np.bincount(p.batches[p.observed],rot[p.observed]))
    return x,mu,rot,mixed

def edge_values(p,root,names,mu,rot,mixed,y):
    out={};counts=[];rotatable=[];changed=[]
    for key in names:
        with np.load(root/(key+'.npz')) as a:
            r,c,w,v,stats=[a[h] for h in ('r','c','w','v','counts')]
        assert np.all(p.t[c]<p.t[r]) and np.all(p.observed[c])
        counts.append(stats)
        rotatable.append(np.bincount(r,mixed[c],minlength=p.N)>0)
        changed.append(np.bincount(r,rot[c]!=y[c],minlength=p.N)>0)
        for label,grades in (('F',y),('R',rot)):
            resid=grades[c]-mu[c]
            out[key,label]=np.column_stack([np.bincount(r,resid*z,minlength=p.N) for z in (w,v)])
    F,R=[np.concatenate([out[k,lab] for k in names],axis=1) for lab in ('F','R')]
    return F,R,np.stack(counts,axis=1),np.stack(rotatable,axis=1),np.stack(changed,axis=1)

def public(p):
    def feats(v):
        s=v['body']
        return [int(v['kind']=='单选'),v['image'],log1p(len(s)),log1p(len(re.findall(r'\d+',s))),len(v['tags'])]
    bank={q:feats(v) for q,v in p.bank.items()}
    return np.array([bank[q] for q in p.q],float)

def opp(p,stats):
    n,b,last=[stats[:,:,k] for k in range(3)]
    elapsed=(p.t[:,None]-p.t[last])/86400
    assert np.all(elapsed[last>=0]>0)
    hours=np.where(last>=0,np.log1p(np.maximum(0.,elapsed)),-1.)
    return np.stack((np.log1p(n),np.log1p(b),hours,(b>0).astype(float)),axis=-1)

def worker(arg):
    out,lock,folder,f=arg
    p=Panel(lock);fit,test=p.masks(f)
    z,src=prior(p,fit,p.y)
    x,mu,rot,mixed=stream(p,p.y,z)
    F,R,c,valid,moved=edge_values(p,source(folder),REL,mu,rot,mixed,p.y)
    assert np.isfinite(x).all() and np.isfinite(F).all() and np.isfinite(R).all()
    assert np.all((mu[p.active]>0)&(mu[p.active]<1))
    assert np.allclose(F[~valid.repeat(2,axis=1)],R[~valid.repeat(2,axis=1)],rtol=0,atol=1e-14)
    if f in (0,5):
        np.savez_compressed(out/f'static{f}.npz',public=public(p),counts=c,opp=opp(p,c),valid=valid,moved=moved)
    np.savez_compressed(out/f'fold{f}.npz',base=x,mu=mu,F=F,R=R,src=src,rot=rot,mixed=mixed)
    return dict(fold=f,train=p.folds[f]['fit'],test=p.folds[f]['test'],first=int((test&p.A).sum()),
                latest_same_time_used=0,with_q_peer=int((test&p.A&(src>=0)).sum()),
                no_history=int((test&p.A&(x[:,X.index('prior_n')]==0)).sum()),
                count_first=int(p.observed.sum()),person_excluded=True)
def run(out,mode='smoke',lock='lock01',folder='edges01',smoke=''):
    assert mode in ('smoke','full')
    spec=dict(rel=REL,base=X,public=S,lock=lock,folder=folder,static=('n','batches','gap','nonempty'),
              files={f:sha(HERE/f) for f in ('features.py','panel.py','common.py')})
    save(out/'settings.json',spec)
    sign(out,[source(lock)/f for f in ['events.jsonl','outcomes_A.jsonl','people.jsonl','bank.jsonl','folds.jsonl']]+[source(folder)/(k+'.npz') for k in REL])
    jobs=[(out,lock,folder,f) for f in ([0] if mode=='smoke' else range(6))]
    if mode=='smoke':res=[worker(jobs[0])]
    else:
        assert read(source(smoke)/'settings.json')==read(out/'settings.json')
        with ProcessPoolExecutor(3) as pool:
            res=[]
            for r in pool.map(worker,jobs):
                print('fold',r['fold'],r['first'],flush=True)
                res.append(r)
        assert sha(out/'fold0.npz')==sha(source(smoke)/'fold0.npz')
        assert sha(out/'static0.npz')==sha(out/'static5.npz')
    lines(out/'samples.jsonl',res)
    print('folds',len(res),'held-out eval rows',sum(x['first'] for x in res))
