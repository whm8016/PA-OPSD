"""Chronological public forecasts. No access to adjudications or external models."""
from collections import defaultdict,deque
from pathlib import Path
import sys, math, json
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from ..tutor_repair.task import write,read,digest,rows
def logit(p):return math.log(p/(1-p))
def sigmoid(s):return 1/(1+math.exp(-max(-30,min(30,s))))
def pack(x,y):
    est=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=1500,tol=1e-7,random_state=1216))
    est.fit(x,y)
    std,lr=est.steps[0][1],est.steps[1][1]
    w=lr.coef_[0]/std.scale_
    bias=lr.intercept_[0]-std.mean_@w
    assert np.isfinite(w).all() and max(lr.n_iter_)<1500
    assert np.allclose(est.decision_function(x),np.asarray(x)@w+bias,atol=1e-8)
    return dict(w=w.tolist(),b=float(bias),n=len(y),steps=int(lr.n_iter_[0]),norm=float(np.linalg.norm(w)))
def region(t):
    u,k,s=t['u'],t['key'],tuple(t['topic'])
    return [(u,),(u,s),('item',k),('peers',s)]
class History:
    def __init__(self):self.n=0;self.total=0.;self.recent=deque(maxlen=6)
    def vector(self):
        n=self.n
        return [math.log1p(n),self.total/(n+4),sum(self.recent)/(len(self.recent)+2),
                self.recent[-1] if n else 0.]
    def add(self,v):
        self.n+=1
        self.total+=v
        self.recent.append(v)
def predict(model,x):
    return sigmoid(model['b']+sum(a*b for a,b in zip(model['w'],x,strict=True))) if model else sigmoid(x[0])
def spans(records):
    j=0
    while j<len(records):
        k=j+1
        while k<len(records) and records[k]['when']==records[j]['when']:k+=1
        yield range(j,k)
        j=k
def observation(state,t,p,arm):
    v=[logit(p)]
    if arm!='cal':
        for k in region(t):v.extend(state[k].vector())
    return v
def reveal(state,t,p,pred,arm):
    if arm=='cal':return
    token=t['y']-dict(raw=0.,fixed=p,live=pred)[arm]
    for i,k in enumerate(region(t)):
        if i<2 or t['group']=='fit':state[k].add(token)
def adapt(rs,base,arm,stop,saved=None):
    state=defaultdict(History)
    ref=None
    models=[]
    preds=np.empty(len(rs))
    train,labels=[],[]
    start=0
    for m in range(1,6):
        end=start
        while end<len(rs) and rs[end]['month']==202100+m:end+=1
        assert end>start
        for g in spans(rs[start:end]):
            for l in g:
                j=start+l
                r=rs[j]
                v=observation(state,r,base[j],arm)
                preds[j]=predict(ref,v) if ref else base[j]
                if m<=stop and r['group']=='fit':
                    train.append(v);labels.append(r['y'])
            for l in g:
                j=start+l
                reveal(state,rs[j],base[j],preds[j],arm)
        if m<=stop:
            ref=pack(train,labels) if saved is None else saved[m-1]
            assert ref['n']==len(labels)
            models.append(ref)
        start=end
    assert start==len(rs)
    return models,preds
def tree(x,y):
    return HistGradientBoostingClassifier(max_iter=105,learning_rate=.055,l2_regularization=2,
        max_leaf_nodes=15,min_samples_leaf=35,early_stopping=False,random_state=1216).fit(x,y)
def run(src,out):
    out.mkdir()
    assert digest(src/'attempts.jsonl')==read(src/'manifest.json')['sha']
    r=rows(src/'attempts.jsonl')
    assert all(a['when']<=b['when'] for a,b in zip(r,r[1:]))
    x=np.asarray([v.pop('features') for v in r])
    y=np.asarray([v['y'] for v in r])
    usable=np.array([v['group']=='fit' for v in r])
    month=np.array([v['month'] for v in r])
    later=month>202012
    rs=[u for u,flag in zip(r,later) if flag]
    fit=usable&~later
    assert x.shape==(len(r),69) and np.isfinite(x).all()
    model=pack(x[fit],y[fit])
    pred={'rate':np.array([z['pfa'] for z in rs]),'linear':np.array([predict(model,g) for g in x[later]])}
    log=dict(base_n=int(fit.sum()),inputs=digest(src/'attempts.jsonl'),entry=digest(__file__),
        seed=1216,linear=model,trees=[],heads={})
    for m in range(4):
        tr=usable&(month<=202100+m)
        tt=tree(x[tr],y[tr])
        assert tt.n_iter_==105
        path=out/f'tree{m}.joblib'
        joblib.dump(tt,path)
        key='base' if not m else 'refit'+str(m)
        pred[key]=tt.predict_proba(x[later])[:,1]
        assert np.array_equal(pred[key],joblib.load(path).predict_proba(x[later])[:,1])
        log['trees'].append(dict(end=int(max(month[tr])),n=int(tr.sum()),sha=digest(path),iterations=tt.n_iter_))
    for arm in ['cal','raw','fixed','live']:
        models,v=adapt(rs,pred['base'],arm,3)
        log['heads'][arm]=models
        pred[arm]=v
        if arm=='live':
            for i in (1,2):
                _,w=adapt(rs,pred['base'],arm,i,models)
                assert np.array_equal(w[month[later]<=202101+i],v[month[later]<=202101+i])
                pred['live'+str(i)]=w
    # In February the first learned heads agree, but their state starts to
    # diverge as soon as the first batch of new answers is revealed.
    assert log['heads']['live'][0]==log['heads']['fixed'][0]
    assert np.array_equal(pred['live'][month[later]==202101],pred['fixed'][month[later]==202101])
    i=next(j for j,r in enumerate(rs) if r['month']==202102)
    assert pred['live'][i]==pred['fixed'][i]
    assert not np.array_equal(pred['live'][month[later]==202105],pred['fixed'][month[later]==202105])
    # Never expose predictions of a refit tree for an earlier or contemporaneous training month.
    with (out/'predictions.jsonl').open('x',encoding='utf8') as f:
        for i,row in enumerate(rs):
            m=row['month']-202100
            predictions={k:float(z[i]) for k,z in pred.items() if not k.startswith('refit') or int(k[-1])<m}
            print(json.dumps(dict(**row,p=predictions),ensure_ascii=False,allow_nan=False),file=f)
    log['sha']=digest(out/'predictions.jsonl')
    write(out/'run.json',log)
    print('rows',len(rs),'trees',[(v['end'],v['n']) for v in log['trees']],'live',[v['n'] for v in log['heads']['live']])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
