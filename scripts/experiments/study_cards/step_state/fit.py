"""Cold-start histories. Scaled feature blocks fixed up front; donor/rotation evaluated without refitting."""
from time import monotonic
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from . import DIR
from .io import rows,lines,write,read,sha,use
from .baseline import orig,load,validate,textpair,model

def sparse_pair(a,tr,te,scale=1):
    vec=DictVectorizer()
    return [mat*scale for mat in (vec.fit_transform(a[i] for i in tr),vec.transform(a[i] for i in te))]

def standard_pair(a,b,scale):
    ss=StandardScaler().fit(a)
    return [ss.transform(v)*scale for v in (a,b)]

def merged(*blocks):
    return [hstack(x,format='csr') for x in zip(*blocks,strict=True)]

def pfa_pair(leaf,a,b,tr,te):
    def encode(ks,z):
        return [dict(zip(('leaf='+t,'success='+t,'failure='+t),(1.,u,v))) for t,(u,v) in zip(ks,z,strict=True)]
    dv=DictVectorizer()
    return dv.fit_transform(encode(leaf[tr],a[:,-2:])), dv.transform(encode(leaf[te],b[:,-2:]))

def trial(c,tr,te,y,z,w,items,leaf,kc,bodies,swap,rot,base):
    k=c['feature_variant']
    a=z[tr,k];b=z[te,0]
    assert np.allclose(w[te,0,10],base[te])
    core=merged(textpair(bodies,tr,te),standard_pair(w[tr,k],w[te,0],.3),
               sparse_pair(items,tr,te,.25),standard_pair(a[:,:11],b[:,:11],.1))
    q=merged(core,sparse_pair(kc,tr,te,.15),standard_pair(a[:,11:31],b[:,11:31],.04))
    M=merged(q,(a[:,31:36]*.5,b[:,31:36]*.5))
    H=[x[:,:-4] for x in M]
    scores={'BKT':b[:,36]}
    checks={}
    for arm,X in [('T',core),('Q',q),('H',H),('M',M),('PFA',pfa_pair(leaf,a,b,tr,te))]:
        clf,p,g=model(X[0],y[tr],X[1])
        scores[arm]=p;checks[arm]=g
        if arm=='M':
            checks[arm]['weights']=clf.coef_[0,-5:].tolist()
            for name,r in [('D',swap),('B',rot)]:
                altered=hstack((q[1],r[te]*.5),format='csr')
                scores[name]=clf.predict_proba(altered)[:,1]
                fixed=(b[:,31:36]==r[te]).all(1)
                assert np.allclose(scores[name][fixed],p[fixed],atol=1e-13,rtol=0.)
    return scores,checks

def run(out,mode,folder,smoke=None):
    cells,ev,it=load()
    w=orig()
    qm={r['q']:r for r in rows(use('algebra02','qmatrix.jsonl'))}
    z=np.load(use(folder,'data.npy'),allow_pickle=False)
    s=rows(use(folder,'samples.jsonl'))
    spec=dict(code={x:sha(DIR/(x+'.py')) for x in ('fit','signals','baseline')},
        data=sha(use(folder,'data.npy')),window=sha(use('replay01','predictions.jsonl')),seed=1218)
    write(out/'settings.json',spec)
    if mode=='smoke':cells=cells[:1]
    else:assert mode=='full' and spec==read(use(smoke,'settings.json'))
    lines(out/'samples.jsonl',cells)
    W={r['i']:r['p'] for r in rows(use('replay01','predictions.jsonl'))}
    items=[{t:1. for t in it[e['q']]['tags']} for e in ev]
    leaf=np.asarray([it[e['q']]['tags'][-1] for e in ev],object)
    kc=[{t:1. for t in qm.get(e['q'],{}).get('kc',[])} for e in ev]
    bodies=np.asarray([it[e['q']]['body'] for e in ev],object)
    for a,b in zip(ev,s,strict=True):
        assert a['i']==b['i'] and a['q']==b['q']
    y=np.array([r['y'] for r in ev])
    alt,rot,base=[np.asarray([v[k] for v in s]) for k in ('swap','rotate','p')]
    stats=[];pred=[]
    begin=monotonic()
    for j,c in enumerate(cells):
        tr,te=validate(c,ev)
        scores,g=trial(c,tr,te,y,z,w,items,leaf,kc,bodies,alt,rot,base)
        stats.append(dict(fold=c['key'],tr=len(tr),te=len(te),gradients=g))
        for h,i in enumerate(te):
            e=ev[i];r=s[i]
            pred.append(dict(**e,fold=c['key'],coded=e['q'] in qm,support=sum(r['n']),donor=r['donor'],
                changed=r['own']!=r['swap'],rotated=r['own']!=r['rotate'],contrast=any(r['own'][1:4]),
                p=dict(W=W[e['i']],**{a:float(v[h]) for a,v in scores.items()})))
        if (j+1)%10==0:print(j+1,len(pred),round(monotonic()-begin,1),flush=True)
    pred.sort(key=lambda x:x['i'])
    if mode=='full':assert [r['i'] for r in pred]==sorted(W)
    lines(out/'gradients.jsonl',stats);lines(out/'predictions.jsonl',pred)
    record=dict(n=len(pred),coded=sum(r['coded'] for r in pred),changed=sum(r['changed'] for r in pred),rotated=sum(r['rotated'] for r in pred))
    write(out/'checks.json',record)
    print(record)
