"""Within the same fitted classifier, decompose simultaneous outcomes into count, lag, streak."""
from itertools import product
from collections import Counter
import numpy as np
from scipy.sparse import hstack
from .clock_features import core,history
from .stream import full_data
from .clock_fit import features,router,fit_pair,readout,audit,TRAIN,data,FOLDS
from .io import sha,use,read,write,lines,rows
from . import DIR

COLS=((3,4,5),(7,),(8,))
def combine(a,b,bits):
    h=a.copy()
    for ix,on in zip(COLS,bits):
        if on:
            for i in ix:h[i]=b[i]
    return h,core(h)

def design(cases):
    ev,y,p,it,qm=full_data(True)
    alt=[y.copy(),y.copy()]
    for row,r in zip(cases,p,strict=True):
        u=r['u'];t=r['time'];q=r['current']
        assert row['index']==u-1
        seq=ev[(u-1)*199:u*199]
        tags=set(it[q]['tags'])
        tie=[e for e in seq if e['t']==t and tags.intersection(it[e['q']]['tags'])]
        z=row['views']
        result={''.join(map(str,bits)):combine(z['Visit'][0],z['O'][0],bits) for bits in product([0,1],repeat=3)}
        for v,m in [('111','O'),('000','Visit')]:
            assert np.allclose(result[v][0],z[m][0],rtol=0,atol=1e-10) and result[v][1]==z[m][1]
        for val in range(2):
            for e in tie:alt[val][e['i']]=val
            result['all'+str(val)]=history(r,seq,it,alt[val],'O')
        row['sensitivity']=result
        row['simultaneous']=dict(n=len(tie),hit=sum(int(y[e['i']]) for e in tie),exact=sum(e['q']==q for e in tie),
                exact_hit=sum(int(y[e['i']]) for e in tie if e['q']==q),
                prior_gap=z['Visit'][1][3],gap=z['O'][1][3],prior_acc=z['Visit'][1][2],acc=z['O'][1][2])
    return cases

def trial(cases,y,tr,te):
    a=lambda k:np.array([r[k] for r in cases])
    q=a('q');t=a('text')
    assert not set(q[tr])&set(q[te])
    h,c=[np.array([r['views']['O'][j] for r in cases]) for j in (0,1)]
    vec,transform=features((t,h,c,a('prior'),.5*a('personal')),tr)
    mat=vec[0]
    tree=router.fit_tree(c[tr][:,[0,1,6,3,4,5]],y[tr],2,16)
    clf,_=fit_pair(mat,y,q,tr,0)
    stats=audit(clf,mat,tr,y,mat.shape[1])
    pred={};raw={}
    tok,ss=transform
    for v in cases[0]['sensitivity']:
        hv,cv=[np.array([cases[i]['sensitivity'][v][j] for i in te]) for j in (0,1)]
        xt=hstack((tok.transform(t[te]),ss[0].transform(hv),.3*ss[1].transform(cv)),format='csr')
        raw[v]=clf.predict(xt);pred[v]=readout(tree,cv,raw[v].copy())
    result=[dict(**{k:cases[i][k] for k in ('index','id','q','ties','support','coded','refilled','simultaneous')},
         pred={k:str(v[j]) for k,v in pred.items()},textclf={k:str(v[j]) for k,v in raw.items()}) for j,i in enumerate(te)]
    return result,stats

def run(out,mode,smoke=None):
    cfg=dict(source=sha(use('clock01','samples.jsonl')),fit=sha(DIR/'clock_parts.py'),
             train=sha(TRAIN),folds=sha(FOLDS),seed=1218)
    write(out/'settings.json',cfg)
    cases=design(rows(use('clock01','samples.jsonl')))
    y=np.array([data.assistant_target(z)['diagnosis'] for z in rows(TRAIN)])
    folds=read(FOLDS)['folds']
    if mode=='smoke':
        tr,te=folds[0]
        cells=[(tr,te[:16])]
    else:
        assert mode=='full' and cfg==read(use(smoke,'settings.json'))
        cells=folds+[[list(range(420)),list(range(420,700))]]
    lines(out/'samples.jsonl',[dict(train=a,test=b) for a,b in cells])
    ref=rows(use('diag01','predictions.jsonl'))
    result=[];trace=[]
    for a,b in cells:
        preds,g=trial(cases,y,np.array(a),np.array(b))
        for e in preds:
            r=ref[e['index']]
            assert e['id']==r['id'] and e['pred']['111']==r['pred']['O'] and e['pred']['000']==r['pred']['fixed_Visit']
        result+=preds;trace.append(g)
        print(len(result),'paired')
    result.sort(key=lambda r:r['index'])
    lines(out/'predictions.jsonl',result)
    lines(out/'gradients.jsonl',trace)
