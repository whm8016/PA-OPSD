"""Student-equal probabilities, conditional rankings and paired person/item-template uncertainty."""
from common import *
from scipy.special import expit,logit
from scipy.optimize import minimize
from numba import njit

def index(x):return np.unique(x,return_inverse=True)[1].astype(np.int32)
def avg(a,uid):
    sizes=np.bincount(uid)
    return np.stack([np.bincount(uid,z)/sizes for z in a.T],axis=1)
def ranks(uid,y):
    # Each pair is an actual mistake (left) and actual correct response (right) of the same person.
    left=[];right=[]
    for i in range(uid.max()+1):
        a=np.flatnonzero((uid==i)&(y==1))
        b=np.flatnonzero((uid==i)&(y==0))
        if not len(a)*len(b):continue
        left.append(np.repeat(a,len(b)));right.append(np.tile(b,len(a)))
    if not left:return np.array([],int),np.array([],int)
    return np.concatenate(left),np.concatenate(right)
def ranking(uid,l,r,pr):
    if len(l)==0:return dict(people=0,pairs=0,auc=None)
    v=index(uid[l]);sz=np.bincount(v)
    def score(p):
        x=p[l];y=p[r]
        return float(np.mean(np.bincount(v,(x>y)+.5*(x==y))/sz))
    return dict(people=len(sz),pairs=len(l),auc={k:score(z) for k,z in pr.items()})

def calibration(uid,y,p):
    # Each learner has mass one. The bins use the original probabilities; no post-hoc repair.
    counts=np.bincount(uid)
    weight=1/(counts[uid]*len(counts));log=logit(p)
    b=np.minimum((p*10).astype(int),9)
    m=np.bincount(b,weight,minlength=10);safe=np.where(m==0,1,m)
    pred=np.bincount(b,weight*p,minlength=10)/safe
    true=np.bincount(b,weight*y,minlength=10)/safe
    ece=float(m@abs(true-pred))
    vals=[dict(bin=j,n=int((b==j).sum()),mass=m[j],predicted=pred[j],observed=true[j]) for j in range(10) if m[j]]
    if len(np.unique(y))<2 or np.ptp(log)<1e-12:return dict(ece=ece,intercept=None,slope=None,bins=vals)
    def fun(a):
        h=a[0]+log*a[1]
        err=weight*(expit(h)-y)
        return weight@(np.logaddexp(0,h)-y*h),np.array([err.sum(),err@log])
    res=minimize(fun,[0.,1.],jac=True,method='BFGS',tol=1.e-8)
    ok=max(abs(res.jac))<1.e-6 and np.isfinite(res.x).all()
    return dict(ece=ece,intercept=float(res.x[0]) if ok else None,slope=float(res.x[1]) if ok else None,bins=vals)

def describe(y,pr,u,t,peer,cl,with_cal=True):
    uid=index(u);names=list(pr);mat=np.column_stack(list(pr.values()))
    assert len(y) and np.isfinite(mat).all() and mat.min()>0 and mat.max()<1
    assert np.isin(y,[0,1]).all()
    loss=-np.log(np.where(y[:,None],mat,1-mat))
    l,r=ranks(uid,y);same=t[l]==t[r];close=abs(peer[l]-peer[r])<=.05
    def auc(mask):return ranking(uid,l[mask],r[mask],pr)
    return dict(n=len(y),people=int(uid.max()+1),errors=int(y.sum()),clusters=len(set(cl)),
        loss=dict(zip(names,avg(loss,uid).mean(0))),brier=dict(zip(names,avg((mat-y[:,None])**2,uid).mean(0))),
        within=ranking(uid,l,r,pr),same_time=auc(same),close=auc(close),tied_close=auc(same&close),
        calibration={k:calibration(uid,y,p) for k,p in pr.items()} if with_cal else {})

@njit(cache=False)
def resample_loss(d,uid,ci,person,cluster):
    # Same resampled people and clusters for every contrast. Renormalize each learner.
    B=person.shape[0];U=person.shape[1];K=d.shape[1]
    offsets=np.zeros(U+1,np.int64)
    for i in uid:offsets[i+1]+=1
    for u in range(U):offsets[u+1]+=offsets[u]
    out=np.zeros((B,2,K))
    temp=np.zeros(K)
    for h in range(B):
        alive=0;wm=0
        for u in range(U):
            temp[:]=0.
            total=0
            for j in range(offsets[u],offsets[u+1]):
                w=cluster[h,ci[j]]
                if w==0:continue
                total+=w
                for k in range(K):temp[k]+=d[j,k]*w
            if total==0:continue
            alive+=1
            a=person[h,u];wm+=a
            for k in range(K):
                v=temp[k]/total
                out[h,0,k]+=v
                out[h,1,k]+=v*a
        for k in range(K):
            out[h,0,k]=out[h,0,k]/alive if alive else np.nan
            out[h,1,k]=out[h,1,k]/wm if wm else np.nan
    return out

@njit(cache=False)
def resample_auc(uid,ci,y,pair_u,ca,cb,which,sign,person,cluster,K):
    # Only keep pairwise differences with unequal rankings between methods.
    # A cluster drawn w times gives its events weight w. A pair has product weight.
    B=person.shape[0];U=person.shape[1];n=len(y)
    out=np.zeros((B,2,K))
    pos=np.zeros(U);neg=np.zeros(U);w0=np.zeros(U);w1=np.zeros(U)
    for h in range(B):
        pos[:]=0.;neg[:]=0.;w0[:]=0.;w1[:]=0.
        for j in range(n):
            if y[j]:pos[uid[j]]+=cluster[h,ci[j]]
            else:neg[uid[j]]+=cluster[h,ci[j]]
        m=0;total=0
        for u in range(U):
            if not (pos[u] and neg[u]):continue
            m+=1;total+=person[h,u]
            w0[u]=1./(pos[u]*neg[u]);w1[u]=person[h,u]*w0[u]
        for z in range(len(which)):
            a=cluster[h,ca[z]]
            if a==0:continue
            b=cluster[h,cb[z]]
            if b==0:continue
            s=sign[z]*a*b
            u=pair_u[z];k=which[z]
            out[h,0,k]+=w0[u]*s
            out[h,1,k]+=w1[u]*s
        for k in range(K):
            out[h,0,k]=out[h,0,k]/m if m else np.nan
            out[h,1,k]=out[h,1,k]/total if total else np.nan
    return out

def bounds(point,person_only,r,keys):
    res={}
    for j,k in enumerate(keys):
        val=float(point[j]);rec=dict(point=val)
        for label,x in [('person',person_only[:,j]),('cluster',r[:,0,j]),('both',r[:,1,j])]:
            x=x[np.isfinite(x)]
            if len(x):
                rec[label]=np.quantile(x,[.025,.975]).tolist()
                rec[label+'_valid']=len(x)
                if label=='both':rec['p_boot']=min(1.,2*(min(int((x<=0).sum()),int((x>=0).sum()))+1)/(len(x)+1))
            else:rec[label]=None;rec[label+'_valid']=0
        res[k]=rec
    return res

def paired(u,cl,y,pr,contrasts,B=5000,do_auc=True,seed=SEED):
    # Returns candidate minus control; negative loss and positive AUC favour candidate.
    keys=[f'{a}-{b}' for a,b in contrasts]
    assert len(keys)==len(set(keys))
    uid=index(u);ci=index(cl);n=int(uid.max()+1);c=int(ci.max()+1)
    rng=np.random.default_rng(seed)
    W=rng.multinomial(n,np.full(n,1/n),size=B).astype(np.int16)
    V=rng.multinomial(c,np.full(c,1/c),size=B).astype(np.int16)
    perm=np.argsort(uid,kind='stable')
    loss={k:-np.log(np.where(y,z,1-z)) for k,z in pr.items()}
    d=np.column_stack([loss[a]-loss[b] for a,b in contrasts])
    m=avg(d,uid);lpoint=m.mean(0)
    both=resample_loss(d[perm],uid[perm],ci[perm],W,V)
    res=dict(n=len(y),nusers=n,clusters=c,draws=B,seed=seed,loss=bounds(lpoint,W.astype(float)@m/n,both,keys))
    for j,k in enumerate(keys):
        res['loss'][k].update(win=int((m[:,j]<-1e-12).sum()),lose=int((m[:,j]>1e-12).sum()),changed=int((abs(d[:,j])>1e-12).sum()))
    if not do_auc:return res
    l,r=ranks(uid,y)
    if len(l)==0:
        res['auc']=None;return res
    who=uid[l];counts=np.bincount(who,minlength=n);active=counts>0
    signs=[];used=[];cols=[]
    within=[]
    def compare(k):
        x=pr[k][l];v=pr[k][r]
        return (x>v).astype(float)+.5*(x==v)
    for j,(a,b) in enumerate(contrasts):
        diff=compare(a)-compare(b)
        within.append(np.bincount(who,diff,minlength=n)[active]/counts[active])
        mask=np.flatnonzero(diff!=0.)
        used.append(mask);signs.append(diff[mask]);cols.append(np.full(len(mask),j,dtype=np.int32))
    used=np.concatenate(used)
    m=np.stack(within,axis=1);U=m.shape[0]
    pw=rng.multinomial(U,np.full(U,1/U),size=B)
    both=resample_auc(uid,ci,y,who[used],ci[l[used]],ci[r[used]],np.concatenate(cols),np.concatenate(signs),W,V,len(keys))
    res.update(mixed=U,pairs=len(l),auc=bounds(m.mean(0),pw.astype(float)@m/U,both,keys))
    return res

def holm(d,keys):
    order=sorted(keys,key=lambda k:d[k]['p_boot'])
    adj=0.
    for j,k in enumerate(order):
        adj=max(adj,min(1.,(len(order)-j)*d[k]['p_boot']))
        d[k]['holm']=adj
