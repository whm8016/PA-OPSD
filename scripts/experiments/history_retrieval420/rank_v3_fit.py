"""Train only from original train citations. Freeze selection before any dev scoring."""
from pathlib import Path
import joblib,sys,numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .rank_v3 import features,logits,order,choose
from .exact_original import labels
from .aligned_rank import SOURCE,SRC,packet
from .live_data import FOLD
from .live_gpu import ROOT,dump,sha,read,rows
from .cardpool import lines
from .live import fields

def linear(x,y,n):
    begin=np.r_[0,np.cumsum(n)[:-1]]
    def fn(w):
        z=x@w
        z-=np.repeat(np.maximum.reduceat(z,begin),n)
        p=np.exp(z)
        s=np.add.reduceat(p,begin)
        return np.log(s).sum()-y@z+.5*w@w, (p/np.repeat(s,n)-y)@x+w
    w=np.zeros(x.shape[1])
    start,g=fn(w)
    opt=minimize(fn,w,jac=True,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':600})
    h=np.random.default_rng(42).normal(size=len(w));h/=np.linalg.norm(h)
    a=opt.x*.5
    err=abs((fn(a+h*1e-5)[0]-fn(a-h*1e-5)[0])/2e-5-fn(a)[1]@h)
    assert err<1e-5 and opt.success and opt.fun<start and np.linalg.norm(opt.jac)<.02
    return opt.x,dict(d=len(w),initial=float(start),final=float(opt.fun),steps=opt.nit,
        grad0=float(np.linalg.norm(g)),grad=float(np.linalg.norm(opt.jac)),delta=float(np.linalg.norm(opt.x)),finite_difference=float(err))

def fit(samples,ref,ids):
    used=[i for i in ids if ref[i]]
    x=np.concatenate([samples[i]['x'] for i in used])
    n=np.array([len(samples[i]['pool']) for i in used])
    y=np.array([float(v['q'] in ref[i])/len(ref[i]) for i in used for v in samples[i]['pool']])
    assert np.allclose(np.add.reduceat(y,np.r_[0,np.cumsum(n)[:-1]]),1.)
    base,a=linear(x[:,:59],y,n)
    ext,b=linear(x,y,n)
    tree=HistGradientBoostingClassifier(max_iter=85,learning_rate=.07,max_leaf_nodes=9,
          min_samples_leaf=14,l2_regularization=2,early_stopping=False,random_state=42)
    tree.fit(x,(y>0).astype(int),sample_weight=np.where(y>0,y,1.))
    return dict(base=base,ext=ext,tree=tree),dict(n=len(ids),supervised=len(used),positives=int((y>0).sum()),
        base=a,ext=b,tree_steps=tree.n_iter_,tree_loss=[float(tree.train_score_[j]) for j in (0,-1)] if len(tree.train_score_) else [])

def run(out,n):
    file=SOURCE/'pool01/features.joblib'
    assert sha(file)==read(file.parent/'status.json')['pool']
    r=joblib.load(file)
    ids=read(ROOT/'pool01/manifest.json')
    ii=[i for i in range(420) if n==420 or r[i]['id'] in ids['pilot']]
    assert len(ii)==n and n in [128,420]
    assert [t['id'] for t in r]==ids['train']+ids['dev']
    folds=read(FOLD)
    assert folds['ids']==ids['train']
    training=SRC/'sft_memory_first.jsonl'
    t=rows(training)
    assert [z['sample_id'] for z in t]==ids['train']
    dump(out/'config.json',dict(n=n,seed=42,objective='max OOF hits@1 + .5*hits@2, then MRR5',features=sha(file),train=sha(training),
        folds=sha(FOLD),panel=ii,api=0,codes={p.name:sha(p) for p in Path(__file__).parent.glob('rank_v3*.py')}))
    refs={i:labels(r[i],packet.data.assistant_target(t[i])['content']) for i in ii}
    samples={i:features(r[i]) for i in ii}
    assert all(refs[i]<={p['q'] for p in samples[i]['pool']} for i in ii)
    summary={};output=[];preds={}
    methods=['base','ext','tree','blend']
    for j,f in enumerate(folds['folds'],1):
        fit_ids=[i for i in f['fit'] if i in refs]
        held=[i for i in f['held'] if i in refs]
        assert not set(held)&set(fit_ids) and len(fit_ids)+len(held)==n
        for func in (lambda i:fields(r[i]['now'])['qid'],lambda i:r[i]['id'].split('||')[1]):
            assert not set(map(func,held))&set(map(func,fit_ids))
        m,report=fit(samples,refs,fit_ids)
        joblib.dump(m,out/f'fold{j}.joblib')
        summary[j]=dict(fit=fit_ids,held=held,**report)
        for i in held:
            s=samples[i]
            preds[i]=dict(id=r[i]['id'],i=i,fold=j,rank={k:order(s,v) for k,v in logits(s,m).items()} if s['pool'] else {k:[] for k in methods})
        print('fit',j,report['supervised'],flush=True)
    assert set(preds)==set(ii)
    metrics={}
    for k in methods:
        first=second=rr=0
        for i in ii:
            hits=[j+1 for j,z in enumerate(preds[i]['rank'][k]) if z['q'] in refs[i]]
            first+=int(1 in hits);second+=sum(v<=2 for v in hits);rr+=1/min(hits) if hits else 0
        metrics[k]=dict(first=first,two=second,rr=rr,utility=first+.5*second)
    key=max(methods,key=lambda k:(metrics[k]['utility'],metrics[k]['rr']))
    summary_data=dict(n=n,people=sum(map(bool,refs.values())),refs=sum(map(len,refs.values())),folds=summary,results=metrics,choice=key)
    lines(out/'oof.jsonl',[dict(**preds[i],ref=sorted(refs[i]),current=r[i]['now']) for i in ii])
    dump(out/'decision.json',summary_data)
    print(metrics,key,flush=True)
    if n==420:
        model,diag=fit(samples,refs,ii)
        model['choice']=key
        joblib.dump(model,out/'model.joblib')
        dump(out/'full.json',diag)
        lines(out/'dev.jsonl',[dict(id=z['id'],selected=choose(features(z),model)) for z in r[420:]])
    dump(out/'status.json',{z.name:sha(z) for z in out.iterdir() if z.suffix in ('.json','.joblib','.jsonl')})
if __name__=='__main__':
    with threadpool_limits(1):run(Path(sys.argv[1]),int(sys.argv[2]))
