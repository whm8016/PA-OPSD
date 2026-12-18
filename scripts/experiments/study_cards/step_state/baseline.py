"""Exact replay of the published window baseline on all 125 time-crossed splits."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import sklearn
from ..math_state.common import checked,MONTHS
from ..math_state.predict_history import model,columns
from .io import sha,read,rows,write,lines,use
from . import DIR

def orig():
    cfg=read(checked("history01","counts.json"))
    ix=columns(cfg["dims"])
    z=np.load(checked("history01","features.npy"),allow_pickle=False)
    base=np.concatenate([z[:,:,ix['hist']],z[:,:,ix['recent']]],2)
    assert base.shape==(15311,6,20)
    return base

def load():
    cells=rows(checked("fit_history01","samples.jsonl"))
    ev=[r for r in rows(use('inventory01','events.jsonl')) if r["prior_index"] is not None]
    Y=[r['y'] for r in rows(use('inventory01','labels.jsonl'))]
    q={x['q']:x for x in rows(use('inventory01','items.jsonl'))}
    u={x['u']:x['user_fold'] for x in rows(use('inventory01','samples.jsonl'))}
    assert len(cells)==125 and all(j==r['prior_index'] for j,r in enumerate(ev))
    for e in ev:e.update(y=Y[e["i"]],cluster=q[e["q"]]['cluster'],sf=u[e['u']],qf=q[e['q']]['item_fold'])
    return cells,ev,q

def validate(c,ev):
    m,s,k=c["key"].split('_')
    assert c["feature_variant"]==int(k)+1
    assert c['train']==[i for i,e in enumerate(ev) if e['sf']!=int(s) and e['qf']!=int(k) and e['t'][:7]<m]
    assert c['test']==[i for i,e in enumerate(ev) if e['sf']==int(s) and e['qf']==int(k) and e['t'][:7]==m]
    return np.array(c['train']),np.array(c['test'])

def textpair(bodies,tr,te):
    tok=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,sublinear_tf=True)
    return tok.fit_transform(bodies[tr]),tok.transform(bodies[te])

def run(out,mode,smoke=None):
    cells,ev,q=load()
    z=orig()
    y=np.array([e['y'] for e in ev])
    b=np.array([q[e['q']]['body'] for e in ev],object)
    ref={r["index"]:r["p"]["window"] for r in rows(checked("more_fit01","predictions.jsonl"))}
    spec=dict(baseline=sha(DIR/'baseline.py'),prior=sha(checked('more_fit01','predictions.jsonl')),
              data=sha(use('inventory01','events.jsonl')),sklearn=sklearn.__version__,seed=1218,api=0)
    write(out/'spec.json',spec)
    if mode=='smoke':cells=cells[:1]
    else:assert mode=='full' and spec==read(use(smoke,'spec.json'))
    lines(out/'samples.jsonl',cells)
    pred=[];audit=[]
    for j,c in enumerate(cells):
        tr,te=validate(c,ev)
        X,W=textpair(b,tr,te)
        u=z[tr,c['feature_variant']];v=z[te,0]
        ss=StandardScaler().fit(u)
        a,b1=[hstack((w,.3*ss.transform(vals)),format='csr') for w,vals in [(X,u),(W,v)]]
        _,p,g=model(a,y[tr],b1)
        worst=max(abs(p[k]-ref[i]) for k,i in enumerate(te))
        assert worst<1e-7,worst
        audit.append(dict(fold=c['key'],delta=float(worst),**g))
        pred.extend(dict(**ev[i],fold=c['key'],p=float(t),original=ref[i]) for i,t in zip(te,p,strict=True))
        if (j+1)%25==0: print('cells',j+1,len(pred),flush=True)
    assert len(set(e['i'] for e in pred))==len(pred)
    if mode=='full':assert len(pred)==8851
    lines(out/'gradients.jsonl',audit)
    lines(out/'predictions.jsonl',sorted(pred,key=lambda e:e['i']))
    result=dict(n=len(pred),cells=len(cells),maxerr=max(x['delta'] for x in audit))
    write(out/'checks.json',result)
    print(result)
