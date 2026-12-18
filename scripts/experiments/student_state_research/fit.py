"""Monthly train-only fits. y=1 means an actual incorrect reply, one observation per target."""
from common import *
from panel import Panel,REL
from model import Data,SPEC,MATCH,setup,find_dupes,fit_lr,alter,GROUPS
from concurrent.futures import ProcessPoolExecutor
import sklearn,scipy
from scipy.special import expit
from collections import defaultdict

FLAGS=('supported','eligible','moved','raw','input','probability')

def cell(out,d,task,month,tr,te,y,smoke):
    C=1. if task=='A' else .05
    a,b,sc,ix,names=setup(d,tr,te,task)
    prefix=f'{task}_{d.fold}_{month}'
    P={};checks={};masks={};param=dict(mean=sc.mean_,scale=sc.scale_,features=np.asarray(names,dtype=str))
    for name,(cats,exposure,grades,layer,fallback) in SPEC.items():
        cols=d.ids(name)+[j for cat in cats for j in ix[cat]]
        assert len(cols)==len(set(cols))
        train=a[:,cols];z=b[:,cols]
        keep,removed=find_dupes(train,[names[j] for j in cols])
        cols=np.asarray(cols,dtype=int)[keep];train=train[:,keep];z=z[:,keep]
        w,bias,p,diag=fit_lr(train,y[tr],z,C)
        param[name+'_idx']=cols
        param[name+'_w']=np.r_[bias,w]
        checks[name]=dict(**diag,dropped=removed)
        P[name]=p
        if not layer:continue
        available=(d.cnt[te][:,[REL.index(k) for k in GROUPS[layer]]]>0).any(1)
        P[name+'_refit']=p.copy()
        P[name]=np.where(available,p,P[fallback])
        score=z@w+bias
        for whole in (False,True):
            key=layer+('_all' if whole else '')
            if whole and (key not in GROUPS or name.startswith('only_')):continue
            # Whole-state diagnostics act on the raw fitted model. The main new-block test uses exact fallback.
            mask=np.ones(len(te),bool) if whole else available
            main=p if whole else P[name]
            for other in (True,False):
                tag=name+('_all' if whole else '')+('_other' if other else '_rotate')
                P[tag],masks[tag],(pos,values)=alter(d,key,te,sc,task,cols,w,score,main,mask,other)
                if smoke:
                    ref=z.toarray()
                    for j,k in enumerate(pos):ref[:,np.flatnonzero(cols==k)[0]]=values[:,j]
                    pred=np.where(mask,expit(ref@w+bias),main)
                    err=np.max(abs(pred-P[tag]))
                    assert err<1.e-11,(name,tag,err)
                    checks[name][tag+'_err']=float(err)
    np.savez_compressed(out/(prefix+'_weights.npz'),**param)
    assert all(np.isfinite(v).all() and (v>0).all() and (v<1).all() for v in P.values())
    return P,checks,masks

def worker(args):
    out,lock,feature,donors,f,mode=args
    p=Panel(lock);fit,test=p.masks(f)
    d=Data(p,source(feature),source(donors),f)
    smoke=mode=='smoke'
    stats=[]
    for task in ('A','B'):
        pool,score,y,ts,clusters=p.supervision(task)
        ids=[];probs=defaultdict(list);flags=defaultdict(list);meta=[]
        for month in (MONTHS[:1] if smoke else MONTHS):
            start=np.datetime64(month,'s').astype('int64')
            mon=np.datetime64(month,'M').astype(int)
            tr=np.flatnonzero(pool&fit&(ts<start))
            te=np.flatnonzero(score&test&(p.month==mon))
            if smoke and task=='A':tr=tr[::4];te=te[:220]
            assert ts[tr].max()<start<=p.t[te].min()
            assert not set(p.u[tr])&set(p.u[te]) and p.u[tr].max()<=420
            if task=='B':assert (ts[tr]>p.t[tr]).all() and (ts[te]>p.t[te]).all()
            t=time.time()
            P,checks,M=cell(out,d,task,month,tr,te,y,smoke)
            for key,v in P.items():probs[key].append(v)
            for key,v in M.items():flags[key].append(v)
            ids.append(te)
            meta.append(dict(f=f,task=task,month=month,ntrain=len(tr),ntest=len(te),train=tr,test=te,
                             latest_reveal=int(ts[tr].max()),first_query=int(p.t[te].min()),models=checks))
            stats.append(dict(f=f,task=task,month=month,n=len(te),fits=len(checks),
                     max_gradient=max(h['grad_max'] for h in checks.values()),min_update=min(h['weight_change'] for h in checks.values()),
                     elapsed=time.time()-t))
            print(f,task,month,len(te),'seconds',round(time.time()-t,2),flush=True)
        ids=np.concatenate(ids);idx=np.argsort(ids);ids=ids[idx]
        if not smoke:assert np.array_equal(ids,p.i[score&test])
        assert len(set(ids))==len(ids)
        tag=out/f'{task}_{f}'
        lines(str(tag)+'_checks.jsonl',meta)
        np.savez_compressed(str(tag)+'_pred.npz',i=ids,y=y[ids],u=p.u[ids],q=p.q[ids],t=p.t[ids],
                          cluster=clusters[ids],peer=d.base[ids,1],**{k:np.concatenate(v)[idx] for k,v in probs.items()})
        np.savez_compressed(str(tag)+'_masks.npz',i=ids,**{k:np.concatenate(v)[idx] for k,v in flags.items()})
    return stats

def run(out,mode='smoke',feature='features01',donors='swap01',smoke=''):
    assert mode in ('smoke','train','external')
    fr=source(feature);sr=source(donors)
    cfg=read(fr/'settings.json');lock=cfg['lock']
    assert read(sr/'settings.json')['folder']==feature
    for k,h in cfg['files'].items():checkfile(HERE/k,h)
    for k in ('swap.py','features.py','panel.py'):checkfile(HERE/k,read(sr/'config.json')['code'][k])
    spec=dict(models=SPEC,flags=FLAGS,loss='event-level mean BCE + ridge / (2*n*C)',target='miss',folds='5 train + 1 public monthly',
              feature=feature,donors=donors,sklearn=sklearn.__version__,scipy=scipy.__version__,
              code={s:sha(HERE/s) for s in ('common.py','model.py','fit.py','panel.py','features.py','swap.py')})
    save(out/'settings.json',spec)
    sign(out,[fr/'status.json',sr/'status.json',source(lock)/'status.json',DOC/'执行约定.md'])
    if mode!='smoke':
        assert read(source(smoke)/'settings.json')==read(out/'settings.json')
        assert read(source(smoke)/'verified.json')['verified_smoke']
    assert disk()>2*2**30
    fs=([0] if mode=='smoke' else (range(5) if mode=='train' else [5]))
    args=[(out,lock,feature,donors,f,mode) for f in fs]
    if len(args)>1:
        with ProcessPoolExecutor(max_workers=3) as pool:res=sum(pool.map(worker,args),[])
    else:res=worker(args[0])
    lines(out/'samples.jsonl',res)
    summary=dict(mode=mode,nfits=sum(x['fits'] for x in res),max_gradient=max(x['max_gradient'] for x in res),
                 min_update=min(x['min_update'] for x in res),rows={t:sum(x['n'] for x in res if x['task']==t) for t in ('A','B')},
                 verified_smoke=mode=='smoke')
    if mode=='smoke':
        for t in ('A','B'):
            with np.load(out/f'{t}_0_pred.npz') as r:
                y=r['y'];z=r['total']
                test=float(-np.log(np.where(y,z,1-z)).mean())
                assert np.isfinite(test)
                summary[t+'_smoke_event_loss']=test
    save(out/'verified.json',summary);print(summary)
