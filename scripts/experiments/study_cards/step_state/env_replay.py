"""Replay logit extrema from the first timestamp. The optimizer in envelope.py is not imported."""
from collections import Counter
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.sparse import hstack
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction import DictVectorizer
from .io import rows,lines,use,read,write,sha
from . import ROOT,DIR
from .stream import full_data,collect,COL,idx,T,L
from .wide import lr,category,SETS

def check_fold(args):
    out,name,details,fold=args
    f=fold['fold']
    ev,y,p,it,qm=full_data(f==5)
    fit=set(fold['train']);held=set(fold['held'])
    assert not fit&held and max(fit)<=420
    targets={}
    for r in rows(use(name,f'points{f}.jsonl')):
        best=targets.get(r['u'])
        if best is None or (r['hi']-r['lo'],-r['i'])>(best['hi']-best['lo'],-best['i']):targets[r['u']]=r
    assert set(targets)<=held
    folds=rows(use(details['wide'],f'splits{f}.jsonl'))
    fitstats=rows(use(details['wide'],f'steps{f}.jsonl'))
    raw=np.load(use(details['stream'],f'fold{f}.npz'))['features']
    seq=sorted(targets)
    ids=np.array([targets[u]['i'] for u in seq])
    changed=[list(y),list(y)]
    evidence={}
    for u in seq:
        r=targets[u];n=r['length'];i=r['i']
        before=sorted([e for e in ev[(u-1)*199:u*199] if e['first'] and e['t']<r['t']],key=lambda e:(e['t'],int(e['q'])))
        assert len(before)==n
        entry=dict(i=i,u=u,fold=r['fold'],past=[e['i'] for e in before])
        for tag,output in zip(('low','high'),changed,strict=True):
            bits=int(r['lmask' if tag=='low' else 'hmask'],16)
            assert bits.bit_length()<=n
            flips=[]
            for j,e in enumerate(before):
                k=e['i']
                assert e['u']==u and k!=i and u not in fit
                output[k]=(bits>>j)&1
                if output[k]!=y[k]:flips.append(k)
            for _,v in groupby(before,lambda x:x['t']):
                a=[e['i'] for e in v]
                assert sum(output[k] for k in a)==sum(y[k] for k in a)
            entry[tag]=flips
        evidence[u]=entry
    matrices=[]
    pos=idx(SETS['L'])
    inv=idx([k for k in SETS['L'] if k not in L+T])
    training=np.array([x['i'] for x in ev if x['u'] in fit])
    maxinv=0.
    for c,alt in enumerate(changed):
        assert all(y[i]==alt[i] for i in list(ids)+list(training))
        altx,_,_=collect(ev,alt,p,it,qm,fit)
        assert np.array_equal(altx[training,:],raw[training,:])
        maxinv=max(maxinv,float(np.max(abs(altx[ids][:,inv]-raw[ids][:,inv]))))
        assert maxinv<1.e-9
        matrices.append(altx[ids].copy())
        del altx
        print(f,'history',c,len(ids),maxinv,flush=True)
    leaf,major,_=category(it,qm,ev)
    err=[]
    for cell,stats in zip(folds,fitstats,strict=True):
        select=np.flatnonzero([targets[u]['fold']==cell['fold'] for u in seq])
        if not len(select):continue
        pick=ids[select]
        assert set(pick).issubset(set(cell['test']))
        tr=np.asarray(cell['train'])
        tags=lambda ix:[{'m='+major[i]:.15,'l='+leaf[i]:.15} for i in ix]
        ve=DictVectorizer()
        core=ve.fit_transform(tags(tr))
        ss=StandardScaler().fit(raw[tr])
        def encode(raw0,tagset):
            z=.1*ss.transform(raw0)
            z[:,idx(L)]=.5*raw0[:,idx(L)]
            return hstack((tagset,z[:,pos]),format='csr')
        A=encode(raw[tr],core)
        B=encode(np.concatenate([raw[pick],matrices[0][select],matrices[1][select]]),ve.transform(tags(np.tile(pick,3))))
        model,pred,audit=lr(A,np.array(y)[tr],B)
        assert audit['sha']==stats['gradients']['L']['sha']
        for j,vals in zip(select,pred.reshape(3,-1).T,strict=True):
            u=seq[j];a=targets[u];diff=max(abs(float(vals[l])-a[k]) for l,k in enumerate(('actual','lo','hi')))
            assert diff<1.e-9
            evidence[u].update(recomputed=vals.tolist(),maxerr=diff,changed_target=False,training_changed=False)
            err.append(diff)
    assert len(err)==len(seq)
    lines(out/f'users{f}.jsonl',list(evidence.values()))
    return dict(fold=f,maxerr=max(err),users=len(err),invariant=maxinv,changed=[sum(bool(v[k]) for v in evidence.values()) for k in ('low','high')])

def run(out,mode,*args):
    cfg=dict(plan=sha(ROOT/'端点复演约定.md'),code=sha(DIR/'env_replay.py'),src=sha(DIR/'stream.py'),api=0)
    write(out/'settings.json',cfg)
    if mode=='smoke':sources=args
    else:
        assert mode=='full' and read(use(args[0],'settings.json'))==cfg
        sources=args[1:]
    jobs=[]
    for name in sources:
        details=read(use(name,'verified.json'))
        for f in rows(use(name,'samples.jsonl')):jobs.append((out,name,details,f))
    if mode=='smoke':jobs=jobs[:1]
    lines(out/'samples.jsonl',[dict(fold=f['fold'],source=n) for _,n,d,f in jobs])
    if len(jobs)>1:
        with ProcessPoolExecutor(max_workers=2) as pool:reports=list(pool.map(check_fold,jobs))
    else:reports=[check_fold(jobs[0])]
    n=sum(x['users'] for x in reports)
    if mode=='full':assert len(reports)==6 and n==690
    write(out/'verified.json',dict(n=n,pairs=2*n,reports=reports,worst=max(x['maxerr'] for x in reports),api=0))
    print(n,max(x['maxerr'] for x in reports))
