"""Information-budget check. Add the opportunity-only historical ease columns to the score-free arm."""
from itertools import groupby
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import exp,log1p,comb,log2
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from .stream import full_data,idx,COL,J,A,L,day
from .wide import SETS,lr,category
from .totals import COLS
from .io import rows,read,lines,use,sha,write
from . import ROOT,DIR,SEED

CONTROL=SETS['P']+['avg_ease','recent_ease']
HISTORY=A+J
def reconstruct(ev,y,F,held):
    # No answer vector enters the state. We retain batch size, count correct, times and frozen item easiness.
    rebuilt=np.zeros((len(ev),len(HISTORY)))
    indices=[];counts=[]
    for u,group in groupby(ev,lambda r:r['u']):
        if u not in held:continue
        prior=[];hits=trials=0;theta=0.
        for t,seq in groupby(group,lambda r:r['t']):
            g=sorted([e for e in seq if e['first']],key=lambda e:int(e['q']))
            if not g:continue
            ids=[e['i'] for e in g]
            dt=day(t);same=[r for r in prior if int(r[0])==int(dt)]
            rates=[(sum(r[1] for r in rows0)+.8)/(len(rows0)+1) for rows0 in (prior,prior[-1:],prior[-3:],prior[-15:],prior[-40:],same)]
            difficulty=[sum(r[2] for r in rows0)/(len(rows0)+1) for rows0 in (prior,prior[-5:])]
            residuals=[sum(r[3] for r in rows0)/(len(rows0)+3) for rows0 in (prior,prior[-5:],prior[-1:],same)]
            easiness=F[ids,COL.index('ease')]
            expected=[1/(1+exp(-1.36-theta-a)) for a in easiness]
            for i,p in zip(ids,expected,strict=True):
                rebuilt[i]=[(hits+4)/(trials+5)]+rates+[theta,p]+difficulty+residuals;indices.append(i)
            n=len(g);k=int(sum(y[i] for i in ids))
            error=k-sum(expected)
            prior.append((dt,k/n,float(easiness.mean()),error/n))
            theta+=.36*error/((1+trials/24)**.5*n**.35)
            hits+=k;trials+=n
            counts.append(dict(u=u,t=t,n=n,k=k,arrangements=comb(n,k)))
    delta=float(abs(rebuilt[indices]-F[indices][:,idx(HISTORY)]).max())
    assert delta<1.e-9,delta
    return delta,counts

def fit(args):
    out,stream,base,s,smoke=args
    fold=s['fold']
    ev,y,p,it,qm=full_data(fold==5)
    y=np.asarray(y)
    F=np.load(use(stream,f'fold{fold}.npz'))['features']
    leaf,major,_=category(it,qm,ev)
    assert set(COLS)-set(CONTROL)==set(A+J)-{'avg_ease','recent_ease'}
    delta,counts=reconstruct(ev,y,F,set(s['held']))
    lines(out/f'batches{fold}.jsonl',counts)
    stats=[];output=[]
    for cell in rows(use(base,f'splits{fold}.jsonl'))[:1 if smoke else None]:
        tr=np.array(cell['train']);te=np.array(cell['test'])
        ss=StandardScaler().fit(F[tr])
        dv=DictVectorizer()
        fun=lambda ids:({'m='+major[i]:.15,'l='+leaf[i]:.15} for i in ids)
        tags=[dv.fit_transform(fun(tr)),dv.transform(fun(te))]
        z=[.1*ss.transform(F[ids]) for ids in (tr,te)]
        pred={};audit={}
        for arm,v in [('P2',CONTROL),('Tot',COLS)]:
            cols=idx(v);a,b=[hstack((tag,block[:,cols]),format='csr') for tag,block in zip(tags,z)]
            _,pred[arm],audit[arm]=lr(a,y[tr],b)
        stats.append(dict(fold=cell['fold'],grad=audit))
        output+=[dict(i=int(i),p={k:float(v[j]) for k,v in pred.items()}) for j,i in enumerate(te)]
        print(cell['fold'],len(te),delta,flush=True)
    lines(out/f'checks{fold}.jsonl',stats)
    return delta,output
def run(out,mode,base,total,stream,smoke=None):
    cfg=dict(plan=sha(ROOT/'总分归因复核.md'),script=sha(DIR/'budget.py'),cols=CONTROL,seed=SEED,stream=sha(use(stream,'settings.json')))
    write(out/'settings.json',cfg)
    cells=rows(use(base,'samples.jsonl'))
    if mode=='smoke':cells=cells[:1]
    else:assert mode=='full' and cfg==read(use(smoke,'settings.json'))
    lines(out/'samples.jsonl',cells)
    jobs=[(out,stream,base,c,mode=='smoke') for c in cells]
    if len(cells)>1:
        with ProcessPoolExecutor(max_workers=3) as pool:parts=list(pool.map(fit,jobs))
    else:parts=[fit(jobs[0])]
    gold={x['i']:x for x in rows(use(base,'predictions.jsonl'))}
    prev={x['i']:x for x in rows(use(total,'predictions.jsonl'))}
    results=[]
    for _,data in parts:
        for x in data:
            i=x['i'];old=prev[i]
            assert abs(old['p']['Tot']-x['p']['Tot'])<1.e-8
            assert gold[i]['y']==old['y']
            joint=dict(old['p'],P2=x['p']['P2'],**{k:gold[i]['p'][k] for k in ['P','L','O','J','T','J0','Rasch']})
            results.append(dict(old,p=joint))
    lines(out/'predictions.jsonl',sorted(results,key=lambda v:v['i']))
    write(out/'verified.json',dict(maxerr=max(k for k,v in parts),folds=[e['fold'] for e in cells],n=len(results)))
    print(len(results),max(k for k,v in parts))
