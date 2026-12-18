"""Conditional, balanced logistic specialist. Fit statistics and vocabulary within folds."""
from .pack import *
from scipy.sparse import hstack,csr_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
import joblib
from threadpoolctl import threadpool_limits

GRID=(.01,.1,1.,10.)
METHODS=('combined','base','neighbors','length')
def arrays(rows,key='hist'):
    return (np.array([r['stem'] for r in rows]),np.array([r[key] for r in rows]),
           np.array([r['shape'] for r in rows]),np.array([r['evidence'] for r in rows]))
def build(inputs,fit,model=None):
    text,h,s,e=inputs
    if model is None:
        tok=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,sublinear_tf=True)
        tok.fit(text[fit])
        model=(tok,[StandardScaler().fit(z[fit]) for z in [h,s,e]])
    tok,scale=model
    H,S,E=[csr_matrix(sc.transform(z)/np.sqrt(z.shape[1])) for sc,z in zip(scale,[h,s,e],strict=True)]
    B=hstack([tok.transform(text),H,S],format='csr')
    return dict(base=B,neighbors=E,length=S[:,[0]],combined=hstack([B,E],format='csr')),model
def objective(X,y,w,c,b):
    a=X@w[:-1]+w[-1]
    value=(np.logaddexp(0,a)-y*a)@b+.5*(w[:-1]@w[:-1])/c
    v=b*(expit(a)-y)
    return float(value),np.r_[X.T@v+w[:-1]/c,v.sum()]
def train(X,y,c,check):
    assert set(y)=={0,1}
    b=np.array([len(y)/2/np.sum(y==z) for z in y])
    model=LogisticRegression(C=c,max_iter=1200,tol=1e-10)
    model.fit(X,y,sample_weight=b)
    assert model.n_iter_[0]<1200
    if not check:return model,None
    w=np.r_[model.coef_[0],model.intercept_]
    v0,g0=objective(X,y,np.zeros_like(w),c,b)
    v,g=objective(X,y,w,c,b)
    norm=np.linalg.norm(g0);u=g0/norm*1e-5
    approx=(objective(X,y,u,c,b)[0]-objective(X,y,-u,c,b)[0])/2e-5
    assert abs(approx-norm)<1e-6 and np.linalg.norm(g)<1e-3 and v<v0 and norm>1e-6
    return model,dict(c=c,n=len(y),transfer=int(y.sum()),first=v0,loss=v,init_grad=float(norm),numeric=float(approx),
                         final_grad=float(np.linalg.norm(g)),dist=float(np.linalg.norm(w)),steps=int(model.n_iter_[0]))
def rules(base,pred,other):
    if base not in (P,T):return {k:base for k in (*METHODS,'agree')}
    return pred|{'agree':pred['combined'] if pred['combined']==other else base}
def balanced(y,p):
    return float(np.mean([(p[y==k]==k).mean() for k in [0,1]]))
def run(out,small):
    out.mkdir()
    source=BASE/'input01'
    assert verify(source)['code']==sha(Path(__file__).with_name('pack.py'))
    rows=read(source/'public.jsonl')
    raw=read(src/'sft_memory_first.jsonl')
    assert len(raw)==420 and all(r['id']==p['sample_id'] for r,p in zip(rows[:420],raw,strict=True))
    labels=np.array([data.assistant_target(p)['diagnosis'] for p in raw])
    indices=np.where(np.isin(labels,[P,T]))[0]
    y=(labels==T).astype(int)
    before=sha(Path(__file__))
    if small:
        sample=np.r_[np.where(labels==P)[0][:6],np.where(labels==T)[0][:6]]
        mats,_=build(arrays(rows),sample)
        _,proof=train(mats['combined'][sample],y[sample],1.,True)
        save(out/'probe.json',dict(indices=sample.tolist(),proof=proof))
        print(proof)
    else:
        assert verify(BASE/'short01')['code']==before
        oof={k:np.full((len(GRID),420),-1) for k in METHODS}
        for tr,va in load(source/'folds.json'):
            a,b=np.intersect1d(indices,tr),np.intersect1d(indices,va)
            mats,_=build(arrays(rows[:420]),a)
            for k in METHODS:
                for j,c in enumerate(GRID):
                    model,_=train(mats[k][a],y[a],c,False)
                    assert np.all(oof[k][j,b]==-1)
                    oof[k][j,b]=model.predict(mats[k][b])
        mats,scale=build(arrays(rows),indices)
        alt,_=build(arrays(rows,'full'),indices,scale)
        reports={};models={}
        for k in METHODS:
            assert np.all(oof[k][:,indices]>=0)
            scores=[balanced(y[indices],v[indices]) for v in oof[k]]
            j=int(np.argmax(scores))
            model,proof=train(mats[k][indices],y[indices],GRID[j],True)
            models[k]=model
            reports[k]=dict(proof=proof,cv=scores,best=j,pred=oof[k][j,indices].tolist())
            print(k,proof,scores)
        path=out/'model.joblib'
        joblib.dump(dict(transform=scale,models=models),path,compress=3)
        saved=joblib.load(path)
        ms,_=build(arrays(rows[420:]),None,saved['transform'])
        p={k:model.predict(ms[k]) for k,model in saved['models'].items()}
        altp=saved['models']['combined'].predict(alt['combined'][420:])
        pred=[]
        for j,r in enumerate(rows[420:]):
            binary={k:T if int(p[k][j]) else P for k in METHODS}
            full=T if int(altp[j]) else P
            pred.append(dict(id=r['id'],qid=r['qid'],base=r['base'],ties=r['ties'],binary=binary,
                        full=full,choices=rules(r['base'],binary,full)))
        write(out/'predictions.jsonl',pred)
        save(out/'training.json',dict(idx=indices.tolist(),targets=y[indices].tolist(),grid=GRID,results=reports))
    save(out/'done.json',dict(code=before,input=sha(source/'done.json'),api=0,short=small,
            hashes={p.name:sha(p) for p in out.iterdir()}))
if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('short','full')
    with threadpool_limits(1):run(BASE/sys.argv[2],sys.argv[1]=='short')
