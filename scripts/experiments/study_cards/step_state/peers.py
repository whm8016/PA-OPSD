"""Disentangle the opportunities and frequency of exposure from item-specific peer outcomes."""
from collections import defaultdict,Counter
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from scipy.sparse import hstack
from concurrent.futures import ProcessPoolExecutor
from . import ROOT,DIR
from .io import read,sha,lines,rows,write,use
from .stream import P,A,T,PEER,COL,idx,full_data,timeblocks
from .wide import MONTHS,category,lr

def replace(ev,y,it,fitted,F):
    item=defaultdict(float);success=Counter();n=Counter()
    pools=defaultdict(dict)
    swapped=F[:,idx(['peer','ease'])].copy()
    links=np.full(len(ev),-1,dtype=np.int32)
    for t,batch in timeblocks(ev):
        changes=defaultdict(list)
        for e in batch:
            i,q=e['i'],e['q']
            if not e['first']:
                assert (F[i]==0).all()
                continue
            leaf=it[q]['tags'][-1];rate=F[i,COL.index('topic_acc')]
            assert abs(item[q]-F[i,COL.index('ease')])<1e-10 and abs((success[q]+6*rate)/(n[q]+6)-F[i,COL.index('peer')])<1e-10
            if n[q]>0:
                for r,j in reversed(pools[leaf,n[q]].items()):
                    if r!=q:
                        assert ev[j]['t']<t and ev[j]['u'] in fitted and n[r]==n[q]
                        links[i]=j
                        swapped[i]=[(success[r]+6*rate)/(n[r]+6),item[r]]
                        break
            if e['first'] and e['u'] in fitted:changes[q].append(i)
        for q,g in changes.items():
            k=len(g)
            leaf=it[q]['tags'][-1]
            if n[q]:del pools[leaf,n[q]][q]
            item[q]+=.52*sum(y[i]-F[i,COL.index('rasch')] for i in g)/((1+n[q]/12)**.5*k**.35)
            success[q]+=sum(y[i] for i in g);n[q]+=k
            pools[leaf,n[q]][q]=g[-1]
    return swapped,links

def worker(args):
    out,source,stream,s,smoke=args
    fold=s['fold']
    ev,y,people,it,qm=full_data(fold==5)
    y=np.asarray(y);leaf,major,_=category(it,qm,ev)
    F=np.load(use(stream,f'fold{fold}.npz'),allow_pickle=False)['features']
    swap,link=replace(ev,y,it,set(s['train']),F)
    np.save(out/f'links{fold}.npy',link,allow_pickle=False)
    a=P+A+T
    b=a+[v for v in PEER if v not in ['peer','ease','topic_acc']]
    v=b+['topic_acc']
    w=a+PEER
    outrows=[];stats=[]
    for c in rows(use(source,f'splits{fold}.jsonl'))[:1 if smoke else None]:
        tr=np.array(c['train']);te=np.array(c['test'])
        dv=DictVectorizer()
        rows_d=lambda key:({'m='+major[i]:.15,'l='+leaf[i]:.15} for i in key)
        tag=[dv.fit_transform(rows_d(tr)),dv.transform(rows_d(te))]
        ss=StandardScaler().fit(F[tr])
        C=[.1*ss.transform(F[ii]) for ii in [tr,te]]
        Z=F.copy();Z[:,idx(['peer','ease'])]=swap
        sz=StandardScaler().fit(Z[tr])
        rep=[.1*sz.transform(Z[ii]) for ii in [tr,te]]
        score={};g={}
        for name,names in [('F',b),('FL',v),('J0',w),('swap',w)]:
            x1,x2=[hstack((t,z[:,idx(names)]),format='csr') for t,z in zip(tag,rep if name=='swap' else C)]
            clf,score[name],g[name]=lr(x1,y[tr],x2)
            if name=='J0':
                ZT=ss.transform(Z[te])*.1
                score['sub']=clf.predict_proba(hstack((tag[1],ZT[:,idx(names)]),format='csr'))[:,1]
        stats.append(dict(fold=c['fold'],checks=g))
        for j,i in enumerate(te):
            outrows.append(dict(i=int(i),other=int(link[i]),p={name:float(z[j]) for name,z in score.items()}))
        print(c['fold'],len(te),flush=True)
    lines(out/f'grad{fold}.jsonl',stats)
    return outrows

def run(out,mode,source,stream,smoke=None):
    info=dict(code=sha(DIR/'peers.py'),source=sha(use(source,'predictions.jsonl')),
              inputs=sha(use(stream,'settings.json')))
    write(out/'settings.json',info)
    folds=rows(use(source,'samples.jsonl'))
    if mode=='smoke':folds=folds[:1]
    else:
        assert mode=='full'
        s=read(use(smoke,'settings.json'))
        assert s['code']==info['code'] and s['inputs']==info['inputs']
    tasks=[(out,source,stream,s,mode=='smoke') for s in folds]
    if len(tasks)>1:
        with ProcessPoolExecutor(max_workers=3) as pool:data=[e for group in pool.map(worker,tasks) for e in group]
    else:data=worker(tasks[0])
    lines(out/'samples.jsonl',folds)
    origin={e['i']:e for e in rows(use(source,'predictions.jsonl'))}
    res=[]
    for r in sorted(data,key=lambda v:v['i']):
        b=origin[r['i']]
        assert abs(b['p']['J0']-r['p']['J0'])<1e-7
        b['p']={'T':b['p']['T'],**r['p']}
        res.append(dict(**b,other=r['other']))
    lines(out/'predictions.jsonl',res)
    print(len(res),sum(e['other']>=0 for e in res))
