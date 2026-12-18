"""Train an L2-regularized pairwise selector only from the independent tutor revisions."""
import hashlib,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import expit,softmax
from scipy.optimize import minimize
from ..harness.cross_queue import read,sha,load

BASE=Path('outputs/pa_opsd/step_guard_20261216_r1')
REV=BASE.parent/'tutor_replay_20261216_r1/input01'
PACK=BASE.parent/'lesson_rank_20261216_r1/pack01'
GRID=(.1,.01,.001,.0001)
ALPHA=(0.,.25,.5,.75,1.)
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,allow_nan=False,indent=1)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def verify(d):
    rec=load(d/'done.json')
    assert all(sha(d/f)==v for f,v in rec['hashes'].items())
    return rec

def features(d):
    done=verify(d)
    cfg=load(d.parent/'config.json')
    assert cfg['updates']==cfg['external']==0 and sha(d.parent/'config.json')==done['cfg']
    assert cfg['code']==sha(Path(__file__).with_name('encode.py'))
    assert cfg['plan']==sha(BASE/'预案.md')
    info=read(d/'input.jsonl')
    rows=read(d/'rows.jsonl')
    h=np.load(d/'vectors.npy',allow_pickle=False).astype(float)
    assert len(info)==len(rows)==done['n'] and h.shape[1]==1536
    mats=[];raw=[];last=[];cursor=0
    for z,r in zip(info,rows,strict=True):
        logits=np.array(r['logits'])
        n=len(logits)
        assert len(z['steps'])==n==len(r['indices']) and r['indices'][-1]==len(r['tokens'])-1
        assert all(r['tokens'][j]==198 for j in r['indices'])
        vec=h[cursor:cursor+n]
        cursor+=n
        norm=np.linalg.norm(vec,axis=1,keepdims=True)
        assert np.isfinite(vec).all() and (norm>0).all()
        mats.append(softmax(-logits)@(vec/norm))
        raw.append(logits.min());last.append(logits[-1])
    assert cursor==len(h)
    return info,np.stack(mats),np.array(raw),np.array(last)

def differences(z):
    assert len(z)%3==0
    x=z.reshape(len(z)//3,3,*z.shape[1:])
    return x[:,1,None]-x[:,[0,2]]

def objective(w,x,lam):
    p=x@w
    loss=np.logaddexp(0.,-p).mean()+lam*(w@w)/2
    grad=lam*w-x.T@expit(-p)/len(p)
    return float(loss),grad

def fit(x,lam):
    x=x.reshape(-1,x.shape[-1])
    init=np.zeros(x.shape[1])
    value,g=objective(init,x,lam)
    assert np.linalg.norm(g)>1.e-9
    result=minimize(objective,init,args=(x,lam),method='L-BFGS-B',jac=True,
         options={'gtol':1e-9,'ftol':1e-14,'maxiter':500,'maxls':40})
    assert result.success and result.nit>0 and result.fun<value and np.linalg.norm(result.jac)<1e-5
    return result.x,dict(start=value,initial_norm=float(np.linalg.norm(g)),steps=int(result.nit),final=float(result.fun),
                          grad=float(np.linalg.norm(result.jac)),distance=float(np.linalg.norm(result.x)))

def scale(z):
    v=float(np.sqrt(np.mean(z*z)))
    assert v>1e-9
    return v

def rate(z):return float(((z>0)+.5*(z==0)).mean())

def folds(q):
    keys=sorted(set(q))
    assert len(keys)==len(q)==43
    parts=np.array_split(np.random.default_rng(1216).permutation(keys),5)
    return [np.isin(q,subset) for subset in parts]

def train(q,x,r,signs,out):
    out.mkdir()
    dx=differences(x)*signs[:,None,None]
    dr=differences(r)*signs[:,None]
    ids=folds(q)
    summaries=[];predictions={};stats=[]
    assert (np.stack(ids).sum(axis=0)==1).all()
    for lam in GRID:
        oof=np.zeros_like(dr);native=np.zeros_like(dr)
        for j,test in enumerate(ids):
            w,log=fit(dx[~test],lam)
            norm=scale(dx[~test]@w)
            raw_norm=scale(dr[~test])
            oof[test]=(dx[test]@w)/norm
            native[test]=dr[test]/raw_norm
            stats.append(dict(fold=j,held_out=np.where(test)[0].tolist(),reg=lam,norm=norm,raw=raw_norm,**log))
        for alpha in ALPHA:
            z=alpha*oof+(1-alpha)*native
            predictions[(lam,alpha)]=z
            summaries.append(dict(reg=lam,alpha=alpha,loss=float(np.logaddexp(0.,-z).mean()),
                                  rate=rate(z),original=rate(z[:,0]),wording=rate(z[:,1])))
    def key(t):return t['loss'],-t['reg'],t['alpha']
    best=min(summaries,key=key)
    alone=min([t for t in summaries if t['alpha']==1],key=key)
    logs={};params={}
    for name,m in [('mix',best),('head',alone)]:
        w,a=fit(dx,m['reg'])
        params[name]=w
        params[name+'_scale']=scale(dx@w)
        params[name+'_oof']=predictions[m['reg'],m['alpha']]
        logs[name]=a
    params.update(raw_scale=scale(dr),alpha=best['alpha'],signs=signs)
    np.savez(out/'model.npz',**params)
    save(out/'report.json',dict(best=best,alone=alone,grid=summaries,folds=stats,full=logs,questions=q))
    print('fit',out.name,best,alone,logs['mix'],flush=True)

def run(out,small):
    out.mkdir()
    root=BASE/('probe02' if small else 'encode01')
    d=root/'train'
    z,x,r,last=features(d)
    original=read(REV/'train.jsonl')
    n=4 if small else 43
    assert len(z)==3*n and len(original)==43
    for i,row in enumerate(z):
        a=original[i//3]
        assert row['split']=='train' and row['j']==i//3 and row['i']==i%3 and row['id']==a['id'] and row['q']==a['q']
        assert row['digest']==digest(a['texts'][i%3])
    lock=dict(code=sha(Path(__file__)),features=sha(d/'done.json'),plan=sha(BASE/'训练约定.md'),ids=[v['id'] for v in original[:n]],
              source=sha(REV/'train.jsonl'),small=small,api=0)
    q=[o['q'] for o in original[:n]]
    if small:
        X=differences(x).reshape(-1,x.shape[1])
        g=objective(np.zeros(x.shape[1]),X,.01)[1]
        assert np.allclose(g,-X.mean(0)/2)
        direction=g/np.linalg.norm(g)
        def f(t):return objective(t*direction,X,.01)[0]
        numerical=(f(1e-5)-f(-1e-5))/2e-5
        assert abs(numerical-g@direction)<1e-8
        w=-g
        assert objective(w,X,.01)[0]<f(0)
        model,proof=fit(X,.01)
        np.savez(out/'short.npz',first=w,converged=model)
        save(out/'update.json',dict(norm=float(np.linalg.norm(g)),numerical=float(numerical),
             first=float(objective(w,X,.01)[0]),initial=f(0),proof=proof))
        print('short',np.linalg.norm(g),numerical,proof)
    else:
        prior=verify(BASE/'short01')
        assert prior['code']==lock['code'] and prior['plan']==lock['plan'] and prior['small']
        assert np.array_equal(x[:12],features(BASE/'probe02/train')[1])
        train(q,x,r,np.ones(n),out/'real')
        train(q,x,r,np.random.default_rng(1216).choice([-1.,1.],n),out/'random')
    assert sha(d/'done.json')==lock['features'] and verify(d)
    save(out/'done.json',dict(**lock,hashes={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))
if __name__=='__main__':
    assert sys.argv[1] in ('short','full') and __debug__
    run(BASE/sys.argv[2],sys.argv[1]=='short')
