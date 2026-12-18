"""Bootstrap and calibration invariants. Explicit repeated-cluster weighted examples."""
from common import *
from estimates import paired,index,ranking,ranks,describe,holm
from sklearn.metrics import roc_auc_score,log_loss

def run(out):
    sign(out,[HERE/'estimates.py',HERE/'verify_score.py'])
    y=np.array([0,0,1,1,0,0,1,0,0,1,1,1]);u=np.repeat([3,4,9],4)
    c=np.array([1,2,1,3,3,1,2,1,1,3,3,3])
    a=np.array([.2,.5,.5,.6,.1,.9,.5,.2,.4,.6,.5,.3]);b=np.array([.1,.6,.2,.1,.1,.4,.1,.2,.8,.6,.9,.8])
    order=np.array([9,0,3,4,1,10,2,11,5,7,6,8]);u,c,y,a,b=[v[order] for v in (u,c,y,a,b)]
    n=240;seed=1218;pr={'x':a,'z':b,'copy':a};con=[('x','z'),('z','x'),('x','copy')]
    r=paired(u,c,y,pr,con,n,True,seed)
    desc=describe(y,pr,u,c,a,c)
    for met in ('auc','loss'):
        assert r[met]['x-copy']['point']==0 and r[met]['x-copy']['both']==[0.,0.]
        np.testing.assert_allclose(r[met]['z-x']['both'],np.negative(r[met]['x-z']['both'][::-1]),atol=1.e-12)
    rng=np.random.default_rng(seed)
    users=index(u);clusters=index(c)
    W=rng.multinomial(3,np.full(3,1/3),size=n)
    V=rng.multinomial(3,np.full(3,1/3),size=n)
    check={}
    def eval_rows(w,v):
        loss=[];rank=[]
        for who,k in enumerate(w):
            ids=np.flatnonzero(users==who)
            pi=np.repeat(ids,v[clusters[ids]])
            if not len(pi) or not k:continue
            def val(x):return -np.log(np.where(y[pi],x[pi],1-x[pi])).mean()
            loss.extend([val(a)-val(b)]*k)
            if len(set(y[pi]))>1:
                rank.extend([roc_auc_score(y[pi],a[pi])-roc_auc_score(y[pi],b[pi])]*k)
        return (np.mean(loss) if loss else np.nan,np.mean(rank) if rank else np.nan)
    ones=np.ones(3,int)
    point=eval_rows(ones,ones)
    for j,met in enumerate(('loss','auc')):
        assert abs(r[met]['x-z']['point']-point[j])<1e-12
    for v in ['cluster','both']:
        data=np.array([eval_rows(W[i] if v=='both' else ones,V[i]) for i in range(n)])
        for j,met in enumerate(('loss','auc')):
            est=np.nanquantile(data[:,j],[.025,.975])
            np.testing.assert_allclose(est,r[met]['x-z'][v],atol=1.e-12)
            assert np.isfinite(data[:,j]).sum()==r[met]['x-z'][v+'_valid']
        check[v]='pass'
    lines(out/'samples.jsonl',(dict(u=j,q=k,y=m,x=t,z=s) for j,k,m,t,s in zip(u,c,y,a,b)))
    save(out/'verified.json',dict(status='pass',explicit=n,check=check,results=r))
    print(check)
