"""Reuse the exact deployed router and four-way classifier under controlled information boundaries."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from . import DIR
from .io import rows,lines,read,write,use,sha
from .clock_features import TYPES
from ..math_state.common import checked,TRAIN,data,FOLDS
from ..math_state.endpoint import features,router,fit_pair,readout,audit

def trial(records,y,tr,te):
    q=np.array([r['q'] for r in records])
    assert not set(q[tr])&set(q[te])
    assert not {records[i]['id'].split('||')[0] for i in tr}&{records[i]['id'].split('||')[0] for i in te}
    t=np.array([r['text'] for r in records])
    qv=DictVectorizer().fit([records[i]['kc'] and dict.fromkeys(records[i]['kc'],1.) or {} for i in tr])
    sparse=qv.transform([dict.fromkeys(r['kc'],1.) for r in records])*.15
    op=np.array([r['prior'] for r in records])
    more=hstack([sparse,.04*StandardScaler().fit(op[tr]).transform(op)],format='csr')
    own=.5*np.array([r['personal'] for r in records])
    stats={};pred={}
    for m in TYPES:
        h,c=[np.array([r['views'][m][j] for r in records]) for j in (0,1)]
        vec,transform=features((t,h,c,op,own),tr)
        mat=vec[0]
        tree=router.fit_tree(c[tr][:,[0,1,6,3,4,5]],y[tr],2,16)
        arms={m:mat}
        if m in ('S','O'):
            arms[m+'Q']=hstack([mat,more],format='csr')
            arms[m+'M']=hstack([mat,more,own],format='csr')
        for arm,X in arms.items():
            clf,_=fit_pair(X,y,q,tr,0)
            pred[arm]=readout(tree,c[te],clf.predict(X[te]))
            stats[arm]=audit(clf,X,tr,y,mat.shape[1])
            if arm=='O':
                tok,ss=transform
                for v in TYPES:
                    hv,cv=[np.array([records[i]['views'][v][j] for i in te]) for j in (0,1)]
                    xt=hstack((tok.transform(t[te]),ss[0].transform(hv),.3*ss[1].transform(cv)),format='csr')
                    pred['fixed_'+v]=readout(tree,cv,clf.predict(xt))
                assert np.array_equal(pred['fixed_O'],pred['O'])
    cases=[dict(**{k:records[i][k] for k in ('index','id','q','ties','support','coded','refilled')},
              pred={a:str(v[j]) for a,v in pred.items()}) for j,i in enumerate(te)]
    return cases,stats

def run(out,mode,smoke=None):
    source=use('clock01','samples.jsonl')
    cfg=dict(source=sha(source),fit=sha(DIR/'clock_fit.py'),train=sha(TRAIN),folds=sha(FOLDS),seed=1218)
    write(out/'settings.json',cfg)
    train=rows(TRAIN)
    y=np.array([data.assistant_target(z)['diagnosis'] for z in train])
    cases=rows(source)
    assert [r['id'] for r in cases[:420]]==[s['sample_id'] for s in train]
    folds=read(FOLDS)['folds']
    if mode=='smoke':
        tr,te=folds[0];tr=np.array(tr)
        tr=np.hstack([tr[y[tr]==label][:6] for label in sorted(set(y))])
        cells=[(tr.tolist(),te[:16])]
    else:
        assert mode=='full' and cfg==read(use(smoke,'settings.json'))
        cells=folds+[[list(range(420)),list(range(420,700))]]
    lines(out/'samples.jsonl',[dict(train=a,test=b) for a,b in cells])
    result=[];trace=[]
    for a,b in cells:
        preds,g=trial(cases,y,np.array(a),np.array(b))
        result.extend(preds)
        trace.append(g)
        print(len(result),'predictions')
    result.sort(key=lambda r:r['index'])
    lines(out/'predictions.jsonl',result)
    lines(out/'gradients.jsonl',trace)
    if mode=='full':
        for r,b in zip(result,rows(checked('boundary01','predictions.jsonl')),strict=True):
            assert r['id']==b['id'] and r['q']==b['q'] and r['ties']==b['ties']
            for a,ref in [('O','original'),('S','strict'),('E','earlier')]:
                assert r['pred'][a]==b[ref],(r['index'],a,b[ref],r['pred'][a])
        print('reproduced',len(result)*3)
