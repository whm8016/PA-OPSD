"""Exact learner-side outcome budget. All tested groups keep item exposures and peer feedback."""
import numpy as np
from itertools import groupby
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.special import expit,logit,softmax
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from scipy.sparse import hstack
from .io import sha,use,read,write,rows,lines
from . import DIR,ROOT,SEED
from .stream import full_data,COL,P,A,T,PEER,J,L,idx,day
from .wide import lr,category,SETS

GRID=np.linspace(-4,4,81)
COLS=[k for k in SETS['O'] if k not in T]
assert set(COLS)==set(SETS['P']+A+J)
def posterior(ts,b,y):
    # Omit y_i * b_i, a constant in theta. Same-time rows get exactly the same posterior.
    x=GRID[None,:]+b[:,None]
    loglik=y[:,None]*GRID[None,:]-np.logaddexp(0.,x)
    age=ts[:,None]-ts[None,:]
    visible=(age>0.).astype(float)
    z=np.zeros((len(ts),6))
    for j,wt in enumerate([visible,visible*np.exp(-np.maximum(0.,age)/30.)]):
        p=softmax(wt@loglik-.5*GRID[None,:]**2,axis=1)
        mu=p@GRID
        var=p@(GRID**2)-mu**2
        assert (var>0).all()
        z[:,3*j:3*j+3]=np.stack([mu,np.sqrt(var),(expit(x)*p).sum(1)],axis=1)
    return z

def remake(ev,it,y,F):
    delta=0.;pastmix=np.zeros(len(ev),bool)
    values=np.zeros((len(ev),6));raw=np.zeros((len(ev),5));rotated=raw.copy()
    n=0;sw=0
    for u,people in groupby(ev,lambda r:r['u']):
        first=[v for v in people if v['first']]
        if not first:continue
        seq=[];prev=defaultdict(list);was=False
        for t,s in groupby(first,lambda r:r['t']):
            batch=sorted(s,key=lambda r:int(r['q']))
            ids=[e['i'] for e in batch];alt=ids[1:]+[ids[0]]
            curr=defaultdict(list)
            for v,j in zip(batch,alt,strict=True):
                i=v['i'];key=it[v['q']]['tags'][-1];pastmix[i]=was
                seq.append((i,j))
                group=prev[key]
                for out,k in [(raw,0),(rotated,1)]:
                    ok=sum(h[k] for h in group);count=sum(h[2] for h in group)
                    out[i]=[np.log1p(ok),np.log1p(count-ok)]+[(sum(h[k]/h[2] for h in s)+3*.8)/(len(s)+3)
                                                                  for s in (group,group[-1:],group[-3:])]
                curr[key].append((y[i],y[j]))
                sw+=int(y[i]!=y[j])
            for key,z in curr.items():prev[key].append((sum(v[0] for v in z),sum(v[1] for v in z),len(z)))
            if 0<sum(y[ids])<len(ids):n+=1;was=True
        ii,jj=np.array(seq).T
        ts=np.array([day(ev[r]['t']) for r in ii])
        b=logit(F[ii,COL.index('peer')])
        a=posterior(ts,b,y[ii]);test=posterior(ts,b,y[jj])
        delta=max(delta,float(abs(a-test).max()))
        values[ii]=a
    assert delta<1.e-10
    assert np.allclose(raw,F[:,idx(T)],atol=1.e-8,rtol=0),np.max(abs(raw-F[:,idx(T)]))
    return values,rotated,pastmix,dict(invariance=delta,mixed=n,different=sw)

def work(args):
    out,source,stream,s,smoke=args
    fold=s['fold']
    ev,y,people,it,qm=full_data(fold==5);y=np.asarray(y)
    cat=category(it,qm,ev);leaf,major=cat[:2]
    data=np.load(use(stream,f'fold{fold}.npz'))
    F=data['features']
    values,rotated,past,info=remake(ev,it,y,F)
    np.savez_compressed(out/f'state{fold}.npz',post=values,rotation=rotated,past=past)
    mixed=F.copy();mixed[:,idx(T)]=rotated;mixed[:,idx(L)]=data['rotate'][:,:12]
    assert np.array_equal(mixed[:,idx(COLS)],F[:,idx(COLS)])
    changed=np.any(np.abs(mixed-F)>1.e-10,axis=1)
    assert not (changed&~past).any()
    result=[];logging=[]
    for c in rows(use(source,f'splits{fold}.jsonl'))[:1 if smoke else None]:
        tr=np.array(c['train']);te=np.array(c['test'])
        dv=DictVectorizer()
        fun=lambda ids:({'m='+major[i]:.15,'l='+leaf[i]:.15} for i in ids)
        tag=[dv.fit_transform(fun(tr)),dv.transform(fun(te))]
        ss=StandardScaler().fit(F[tr]);sd=StandardScaler().fit(values[tr])
        z=[.1*ss.transform(F[ii]) for ii in [tr,te]]
        v=[.1*sd.transform(values[ii]) for ii in [tr,te]]
        t=.1*ss.transform(mixed[te])
        for i,j in enumerate([tr,te]):z[i][:,idx(L)]=F[j][:,idx(L)]*.5
        t[:,idx(L)]=mixed[te][:,idx(L)]*.5
        score={'Grid':values[te,2],'Decay':values[te,5]};g={}
        for name,cols,extra in [('P',SETS['P'],False),('Tot',COLS,False),('TotPost',COLS,True),('L',SETS['L'],False)]:
            ix=idx(cols)
            mats=[hstack([tag[j],z[j][:,ix]]+([v[j]] if extra else []),format='csr') for j in (0,1)]
            fit,score[name],g[name]=lr(mats[0],y[tr],mats[1])
            if name=='L':
                score['Rot']=fit.predict_proba(hstack((tag[1],t[:,ix]),format='csr'))[:,1]
                assert np.allclose(score['Rot'][~changed[te]],score['L'][~changed[te]],atol=1.e-8,rtol=0)
        logging.append(dict(fold=c['fold'],g=g))
        for j,i in enumerate(te):
            result.append(dict(i=int(i),mixed=bool(past[i]),moved=bool(changed[i]),
                   p={k:float(a[j]) for k,a in score.items()}))
        print(c['fold'],len(te),flush=True)
    write(out/f'checks{fold}.json',info)
    lines(out/f'grad{fold}.jsonl',logging)
    return result

def run(out,mode,folder,stream,smoke=None):
    cfg=dict(input=sha(use(stream,'settings.json')),script=sha(DIR/'totals.py'),plan=sha(ROOT/'批次总分约定.md'))
    write(out/'settings.json',cfg)
    jobs=rows(use(folder,'samples.jsonl'))
    if mode=='smoke':jobs=jobs[:1]
    else:assert mode=='full' and cfg==read(use(smoke,'settings.json'))
    lines(out/'samples.jsonl',jobs)
    tasks=[(out,folder,stream,s,mode=='smoke') for s in jobs]
    if len(tasks)>1:
        with ProcessPoolExecutor(max_workers=3) as pool:data=[x for group in pool.map(work,tasks) for x in group]
    else:data=work(tasks[0])
    refs={x['i']:x for x in rows(use(folder,'predictions.jsonl'))}
    allrows=[]
    for x in sorted(data,key=lambda v:v['i']):
        e=refs[x['i']]
        for a in ['P','L']:assert abs(x['p'].pop(a)-e['p'][a])<1.e-7
        allrows.append(dict(e,p=x['p'],mixed=x['mixed'],moved=x['moved']))
    lines(out/'predictions.jsonl',allrows)
    write(out/'contrasts.json',dict(pairs=['Tot-P','O-Tot','L-Tot','L-Rot','TotPost-Tot','TotPost-L','Grid-Rasch','Decay-Grid']))
    print(len(data),sum(x['moved'] for x in allrows))
