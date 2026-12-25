"""Train on original explicit past citations only. No dev targets in this stage."""
import sys,shutil,joblib
import numpy as np
from scipy.optimize import minimize
from .live import packet,policy,render,NAMES,GROUPS
from .live_data import B,SRC,FOLD,Path,sha,read,rows,lines,dump
from ..study_cards.harness.learn import mentioned
from threadpoolctl import threadpool_limits

def train(panel,labels,drop):
    X=[];ys=[]
    for r,ref in zip(panel,labels,strict=True):
        q=[p['q'] for p in r['pool']]
        g=mentioned(ref['content']) & set(q)
        if not g:continue
        X.append(r['x'])
        ys.append(np.array([1/len(g)/q.count(t) if t in g else 0 for t in q]))
    start=np.cumsum([0]+[len(y) for y in ys[:-1]])
    x=np.vstack(X)
    x[:,drop]=0.
    y=np.concatenate(ys)
    assert np.allclose(np.add.reduceat(y,start),1)
    n=np.array([len(t) for t in ys])
    def calc(w):
        logits=x@w
        logits-=np.repeat(np.maximum.reduceat(logits,start),n)
        p=np.exp(logits)
        z=np.add.reduceat(p,start)
        return np.log(z).sum()-y@logits+.5*w@w,(p/np.repeat(z,n)-y)@x+w
    w=np.zeros(x.shape[1])
    init,grad=calc(w)
    res=minimize(calc,w,jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':1e-10})
    assert res.success and res.fun<init and np.linalg.norm(res.x)>0 and not np.any(res.x[drop])
    return dict(weights=res.x.tolist(),supervised=len(ys),initial=float(init),loss=float(res.fun),
                initial_grad=float(np.linalg.norm(grad)),final_grad=float(np.linalg.norm(res.jac)),iterations=res.nit)

def run(out,pool,size):
    assert read(pool/'status.json')['features']==sha(pool/'features.joblib')
    records=joblib.load(pool/'features.joblib')
    manifest=read(pool/'manifest.json')
    tr=list(rows(SRC/'sft_memory_first.jsonl'))
    assert [a['id'] for a in records]==manifest['train']+manifest['dev']
    fit=[i for i in range(420) if size==420 or records[i]['id'] in manifest['pilot']]
    assert size in [128,420] and len(fit)==size
    folds=read(FOLD)['folds']
    models={'rank':[],'legacy26':GROUPS['structure'],**{'no_'+k:v for k,v in GROUPS.items() if k!='structure'},
            'semantic':GROUPS['position']+GROUPS['time']+GROUPS['outcome']}
    config=dict(size=size,features=NAMES,drop=models,groups=folds,seed=42,source=sha(Path(__file__)),live=sha(Path(__file__).with_name('live.py')),pool=sha(pool/'features.joblib'),labels=sha(SRC/'sft_memory_first.jsonl'))
    dump(out/'config.json',config)
    dump(out/'manifest.json',dict(fit=[records[i]['id'] for i in fit],dev=manifest['dev']))
    shutil.copyfile(pool/'paths.json',out/'paths.json')
    ref=[packet.data.assistant_target(r) for r in tr]
    X=np.array([r['v'] for r in records],dtype=object)
    y=np.array([r['diagnosis'] for r in ref])
    z=np.array([packet.router.numeric(v) for v in X])
    result={}
    for j,f in enumerate([dict(fit=fit,held=list(range(420,560))),*folds]):
        train_ids=[i for i in f['fit'] if i in fit]
        test=[i for i in f['held'] if j==0 or i in fit]
        assert not set(train_ids)&set(test)
        clf=packet.router.qp.fit(X,y,np.array(train_ids),0,0)
        tree=packet.router.fit_tree(z[train_ids],y[train_ids],2,16)
        diag=(clf,tree,dict(confidence=.9,mode='recall_concept'))
        weights={k:train([records[i] for i in train_ids],[ref[i] for i in train_ids],drop)
                 for k,drop in models.items()}
        dump(out/('weights.json' if not j else f'fold{j}.json'),weights)
        joblib.dump(diag,out/('diagnosis.joblib' if not j else f'fold{j}.joblib'))
        for i in test:
            r=records[i]
            opts,trace,label=policy(r,{k:m['weights'] for k,m in weights.items()},diag)
            assert i not in result
            result[i]=dict(i=i,id=r['id'],fold=j,options=opts,trace=trace,label=label)
        print('fold',j,len(train_ids),len(test),weights['rank']['supervised'],flush=True)
    assert set(result)==set(fit+list(range(420,560)))
    lines(out/'blind.jsonl',[result[i] for i in sorted(result)])
    for arm in ('old','rule','mix','reverse','one','dynamic','retain','full','stats'):
        for split,ii in [('train',fit),('dev',range(420,560))]:
            lines(out/(split+'_'+arm+'.jsonl'),[render(records[i],result[i]['options'][arm],result[i]['label']) for i in ii])
    dump(out/'status.json',dict(predictions=sha(out/'blind.jsonl'),fit=size,dev=140))
if __name__=='__main__':
    with threadpool_limits(1):run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
