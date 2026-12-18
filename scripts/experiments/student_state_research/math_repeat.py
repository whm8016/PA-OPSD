"""Predict recurrence at the wrong anchor. No access to the future item in model inputs."""
from common import *
from augment import settings,Augment,Precise,COMP,PREV,MATH,ADD,find_dupes,fit_lr,expit
from math_link import RULES
def cell(path,d,month,tr,te,y,smoke):
    active=np.unique(y[tr]).size==2
    meta={};pred={};flags={}
    if active:
        M,sc,names,group=d.design(tr,te)
        param=dict(mean=sc.mean_,scale=sc.scale_,columns=np.array(names))
    else:
        rate=(y[tr].sum()+1.)/(len(tr)+2.)
        param=dict(constant=rate)
    for k in COMP:
        if active:
            ix=d.select(k,group)
            mask,drop=find_dupes(M[:len(tr),ix],[names[j] for j in ix]);ix=ix[mask]
            w,b,v,check=fit_lr(M[:len(tr),ix],y[tr],M[len(tr):,ix],.05)
            logits=M[len(tr):,ix]@w+b
            param[k+'_idx']=ix;param[k+'_weight']=np.r_[b,w]
            meta[k]=dict(dropped=drop,**check)
        else:
            ix=np.array([],int);w=np.array([]);sc=None
            v=np.full(len(te),rate);logits=np.log(v/(1-v))
            meta[k]=dict(constant=rate,class0=sum(y[tr]==0),class1=sum(y[tr]==1))
        if k not in PREV+MATH:
            pred[k]=v
            continue
        back=pred[k+'_opp'] if k in PREV else pred['exposure']
        pred[k]=np.where(d.available(te,k),v,back)
        for mode in ADD:
            tag=k+'_'+mode
            if not active:
                class Scale:
                    mean_=np.zeros(len(d.names));scale_=np.ones(len(d.names))
                sc=Scale()
            pred[tag],flags[tag],(ids,alt)=d.replace(k,mode,te,sc,ix,w,logits,back)
            if active and smoke:
                z=M[len(tr):,ix].toarray()
                z[:,ids]=alt
                expected=np.where(d.available(te,k),expit(z@w+b),back)
                assert np.max(abs(expected-pred[tag]))<1e-11
            if not active:assert not np.any(flags[tag]&48)
    assert all(np.all((v>0)&(v<1)) for v in pred.values())
    np.savez_compressed(path/f'{d.fold}_{month}_w.npz',**param)
    return pred,flags,meta,active
def dataset(p,root,r):
    y=np.full(p.N,-1,np.int32);end=np.full_like(y,-1)
    for x in rows(root/f'outcomes_{r}.jsonl'):
        i,j=x['i'],x['j']
        assert end[i]<0 and p.Bpool[i] and p.t[i]<p.t[j] and p.u[i]==p.u[j]
        assert p.y[i]==0 and 1-p.y[j]==x['label'] and int(round(p.t[j]*1000))==x['reveal_ms']
        y[i]=x['label'];end[i]=j
    return y,end
def run(out,mode='smoke',smoke='',lock='math_links01'):
    assert mode in ('smoke','full')
    small=mode=='smoke'
    p=Precise();root=source(lock)
    frozen=read(root/'frozen.json');checkfile(root/'samples.jsonl',frozen['samples'])
    base=settings()
    sig=dict(aug=base,lock=lock,rules=list(RULES),models=list(COMP),C=.05,fit=sha(HERE/'math_repeat.py'),fallback='beta_1_1')
    sign(out,[root/'status.json',*[source(base[k])/'status.json' for k in ('edges','items','features','donors')],DOC/'数学配对与错题定位约定.md'])
    save(out/'settings.json',sig)
    if not small:assert read(source(smoke)/'settings.json')==sig and read(source(smoke)/'verified.json')['smoke']
    datasets={r:dataset(p,root,r) for r in RULES}
    written=[];checks=[];empty=[]
    for r in RULES:(out/r).mkdir()
    for f in ([5] if small else range(6)):
        d=Augment(p,f);fit,test=p.masks(f)
        for r,(y,end) in datasets.items():
            for month in (MONTHS[:2] if small else MONTHS):
                m=np.datetime64(month,'M').astype(int)
                tr=p.i[p.Bpool&fit&(end>=0)&(p.month[end]<m)]
                te=p.i[p.Banchor&test&(end>=0)&(p.month==m)]
                if not len(te):
                    empty.append([f,r,month,len(tr)])
                    continue
                assert not set(p.u[tr])&set(p.u[te]) and np.all(p.t[end[tr]]<p.t[te].min())
                a,b,info,active=cell(out/r,d,month,tr,te,y,small)
                checks.append(dict(r=r,f=f,month=month,tr=tr,te=te,active=active,models=info,latest=p.t[end[tr]].max() if len(tr) else None,
                                   earliest=p.t[te].min(),weights=sha(out/r/f'{f}_{month}_w.npz')))
                for z,i in enumerate(te):
                    written.append(dict(r=r,i=i,u=p.u[i],split=split(p.u[i]),j=end[i],intact=end[i]==datasets['fixed'][1][i],
                        y=y[i],peer=d.peer[i],active=active,probs={k:v[z] for k,v in a.items()},flags={k:v[z] for k,v in b.items()},
                        donors={k:v[i] for k,v in d.who.items()}))
        print('fold',f,len(written),flush=True)
    lines(out/'samples.jsonl',written);lines(out/'checks.jsonl',checks);save(out/'empty_cells.json',empty)
    diag=[m for z in checks if z['active'] for m in z['models'].values()]
    if not small:
        for r,(y,j) in datasets.items():assert sorted(x['i'] for x in written if x['r']==r)==p.i[(j>=0)&p.Banchor].tolist()
    info=dict(smoke=small,models=len(diag),n=len(written),max_gradient=max(v['grad_max'] for v in diag),
            min_change=min(v['weight_change'] for v in diag),constant_rows=sum(not v['active'] for v in written),
            summaries={r:[sum(v['r']==r and v['split']==sp for v in written) for sp in SPLITS] for r in RULES})
    save(out/'verified.json',info);print(info)
