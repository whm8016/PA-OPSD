"""Learn conditional preferences from same-learner natural training replies only."""
from .freeze import *
from ...tutor_switch import fit as sw
from scipy.special import expit
import numpy as np
SW=BASE.parent/'tutor_switch_20261216_r1'
COLS={'all':[0,1,2],'math':[0],'ped':[1],'length':[2],'both':[0,1],'random':[0,1,2]}
def files():
    paths=[Path(__file__),Path(sw.__file__),BASE/'自然偏好校准.md',BASE/'校准分折.md',
          BASE/'train01/done.json',SW/'input01/train.jsonl',SW/'input01/lock.json',
          SW/'encode01/done.json',sw.LABEL,SW/'input01/key.jsonl']
    return {str(p):sha(p) for p in paths}
def features_train():
    assert verify(BASE/'train01')['n']==231
    assert all(sha(Path(f))==h for f,h in load(SW/'input01/lock.json').items())
    d=SW/'encode01'
    verify(d)
    assert load(d/'config.json')['lock']==load(PRIOR/'encode01/config.json')['lock']
    enc={(r['question'],tuple(r['steps'])):r['scores'][-1] for r in read(d/'rows.jsonl')}
    records=read(SW/'input01/train.jsonl')
    b,m,_=sw.labels(SW)
    tags=np.column_stack([b,m.reshape(-1,2)]).astype(int)
    assert tags.shape==(77,3)
    x=[];pairs=[];idx=[];stems=[]
    for j,(t,r) in enumerate(zip(records,read(BASE/'train01/rows.jsonl'),strict=True)):
        assert digest(t['text'])==r['digest'] and t['id']==r['id']
        assert j//3==r['i'] and j%3==int(r['arm'])
        x.append([enc[sw.key(t)],r['ped'],math.log1p(len(t['text']))])
        if j%3==0:stems.append(t['stem'])
    X=np.array(x).reshape(77,3,3)
    assert len(set(stems))==74 and np.isfinite(X).all()
    for t,y in enumerate(tags):
        valid=[[i,j] for i in range(3) for j in range(3) if y[i]>y[j]]
        if not valid:continue
        assert len(valid)==2
        pairs.append([X[t,i]-X[t,j] for i,j in valid])
        idx.append(t)
    return X,tags,np.array(stems),np.asarray(pairs),np.array(idx)
def objective(x,w):
    u=x@w
    r=expit(-u)
    y=np.logaddexp(0,-u).mean()+.05*w@w
    g=.1*w-x.T@r/len(x)
    H=x.T@((r*(1-r))[:,None]*x)/len(x)+.1*np.eye(len(w))
    return y,g,H
def optimize(x):
    w=np.zeros(x.shape[1]);loss,g,H=objective(x,w)
    eps=np.eye(len(w))*1e-5
    numeric=np.array([(objective(x,e)[0]-objective(x,-e)[0])/2e-5 for e in eps])
    assert np.allclose(g,numeric,rtol=1e-6,atol=1e-8)
    first=loss;start=g.copy()
    for step in range(40):
        if np.linalg.norm(g)<1e-10:break
        v=np.linalg.solve(H,g);rate=1.
        while objective(x,w-rate*v)[0]>loss-1e-4*rate*g@v+1e-14:
            rate*=.5
            assert rate>1e-8
        w-=rate*v
        loss,g,H=objective(x,w)
    assert np.linalg.norm(g)<1e-9 and loss<=first
    return w,dict(first=float(first),loss=float(loss),grad0=start.tolist(),numeric=numeric.tolist(),
                 final=float(np.linalg.norm(g)),steps=step,distance=float(np.linalg.norm(w)))
def fit(X,pairs,idx,stems,train,key):
    cols=COLS[key]
    trainset=X[train]
    scale=np.sqrt(np.mean((trainset-trainset.mean(1,keepdims=True))**2,axis=(0,1)))
    assert (scale>0).all()
    mask=train[idx]
    xx=pairs[mask]/scale
    if key=='random':
        uniq=sorted(set(stems[train]))
        sign=dict(zip(uniq,np.random.default_rng(1216).choice([-1,1],len(uniq))))
        xx=xx*np.array([sign[v] for v in stems[idx[mask]]])[:,None,None]
    x=xx.reshape(-1,3)[:,cols]
    w,proof=optimize(x)
    weight=np.zeros(3);weight[cols]=w
    return weight/scale,dict(proof=proof,standard=weight.tolist(),scale=scale.tolist(),weight=(weight/scale).tolist(),groups=int(mask.sum()))
def run(out,short):
    out.mkdir()
    lock=files()
    X,y,stems,pairs,idx=features_train()
    mask=np.ones(77,dtype=bool)
    if short:
        mask[:]=False;mask[idx[:4]]=True
        _,p=fit(X,pairs,idx,stems,mask,'all')
        assert p['proof']['distance']>0 and p['groups']==4
        save(out/'update.json',p)
        print(p['proof'])
    else:
        assert verify(BASE/'short01')['files']==lock
        folds=np.array_split(np.random.default_rng(1216).permutation(sorted(set(stems))),5)
        report={};preds={}
        for k in COLS:
            cv=np.full((77,3),np.nan)
            logs=[]
            for fold in folds:
                test=np.isin(stems,fold)
                assert not set(stems[test])&set(stems[~test])
                w,p=fit(X,pairs,idx,stems,~test,k)
                cv[test]=X[test]@w
                logs.append(dict(test=np.where(test)[0].tolist(),**p))
            assert np.isfinite(cv).all()
            wins=[(cv[i,a]>cv[i,b])+.5*(cv[i,a]==cv[i,b]) for i in idx
                        for a in range(3) for b in range(3) if y[i,a]>y[i,b]]
            w,full=fit(X,pairs,idx,stems,mask,k)
            report[k]=dict(n=len(wins),wins=sum(wins),selected=int(y[np.arange(77),cv.argmax(1)].sum()),
                           folds=logs,model=full)
            preds[k]=cv.tolist()
            print(k,len(wins),sum(wins),report[k]['selected'],full['standard'])
        save(out/'features.json',dict(X=X.tolist(),labels=y.tolist(),idx=idx.tolist(),stems=stems.tolist(),cv=preds))
        save(out/'results.json',report)
    assert files()==lock
    save(out/'done.json',dict(files=lock,api=0,short=short,hashes={f.name:sha(f) for f in out.iterdir()}))
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('short','full')
    run(BASE/sys.argv[2],sys.argv[1]=='short')
