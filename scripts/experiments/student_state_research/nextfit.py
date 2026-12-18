"""Real next event when the next timestamp contains exactly one historical question, reattempts included."""
from common import *
from precise import Precise
from features import prior,stream,public,X,P,H,S
from model import catrow,fit_lr,find_dupes
from estimates import paired,describe
from collections import defaultdict
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix,hstack
def all_inputs(p,fit,meta,y):
    # p.active includes repeats as queries. Only the historical first attempts update the general state.
    z,peer=prior(p,fit,y)
    groups=[p.i[(u-1)*199:u*199] for u in range(1,701)]
    base,mu,_,_=stream(p,y,z,groups)
    reps=np.zeros((p.N,4))
    ix=p.i[meta['eligible']&(meta['prior_count']>0)]
    for i in ix:
        j=meta['last'][i];g=groups[p.u[i]-1];h=g[(p.q[g]==p.q[i])&(p.t[g]<p.t[i])]
        last=h[p.t[h]==p.t[j]]
        assert j==h[-1] and p.t[j]<p.t[i] and len(h)==meta['prior_count'][i]
        reps[i]=np.log1p(len(h)),np.log1p((p.t[i]-p.t[j])/86400),1.,float(np.mean(y[last]))-.5
    return base,reps
def run(out,mode='smoke',smoke='',lock='next_lock01',ref='ms_full01'):
    small=mode=='smoke';assert mode in ('full','smoke')
    p=Precise();p.active[:]=True
    root=source(lock)
    sign(out,[root/'factors.npz',source(ref)/'status.json',source('score_check01')/'verified.json'])
    cfg={k:sha(HERE/k) for k in ('nextfit.py','next_lock.py','features.py','precise.py','estimates.py','model.py')}
    save(out/'settings.json',dict(lock=lock,features=ref,code=cfg,task='next single including retries',C=1.))
    if not small:
        assert read(source(smoke)/'verified.json')['smoke'] and read(source(smoke)/'settings.json')==read(out/'settings.json')
    with np.load(root/'factors.npz') as z:meta=dict(z)
    surface=public(p);cat={q:catrow(x,'base') for q,x in p.bank.items()}
    records=[];cells=[]
    for f in ([0] if small else range(6)):
        fit,test=p.masks(f)
        base,reps=all_inputs(p,fit,meta,p.y)
        with np.load(source(ref)/f'fold{f}.npz') as z:
            assert np.allclose(z['base'][p.observed],base[p.observed],atol=1e-12,rtol=0)
        if small:
            cut=np.datetime64('2021-01-14','s').astype(int)
            alt=p.y.copy();alt[(p.i<p.n)&(p.t>=cut)]=1-alt[(p.i<p.n)&(p.t>=cut)]
            b,r=all_inputs(p,fit,meta,alt)
            assert np.array_equal(b[p.t<=cut],base[p.t<=cut]) and np.array_equal(r[p.t<=cut],reps[p.t<=cut])
        dense=np.column_stack([surface,reps[:,:3],base,reps[:,3]])
        names=list(S)+['prior_repeat_count','prior_repeat_gap','retry']+list(X)+['last_same_q']
        for month in (MONTHS[:1] if small else MONTHS):
            m=np.datetime64(month,'M').astype(int)
            tr=p.i[fit&meta['eligible']&(p.month<m)];te=p.i[test&meta['evaluate']&(p.month==m)]
            if small:te=te[:220]
            assert len(te) and np.max(p.t[tr])<np.min(p.t[te]) and not set(p.u[tr])&set(p.u[te])
            d=np.r_[tr,te];sc=StandardScaler().fit(dense[tr]);num=sc.transform(dense[d])*.1
            num[:,-1]=dense[d,-1]*.5
            vec=DictVectorizer().fit([cat[q] for q in np.unique(p.q[tr])])
            mat=vec.transform([cat[q] for q in p.q[d]])*.15
            nms=names+list(vec.get_feature_names_out());check={};pr={}
            param=dict(mean=sc.mean_,scale=sc.scale_,names=np.array(nms))
            for name,ncol in [('opportunity',len(S)+3+len(P)+len(H)),('total',len(names)-1),('retry',len(names))]:
                values=hstack([csr_matrix(num[:,:ncol]),mat],format='csr')
                kept,drop=find_dupes(values[:len(tr)],names[:ncol]+nms[len(names):])
                w,b,z,diag=fit_lr(values[:len(tr),kept],1-p.y[tr],values[len(tr):,kept],1.)
                check[name]=dict(**diag,dropped=drop)
                param[name+'_w']=np.r_[b,w];param[name+'_ix']=kept
                pr[name]=z if name!='retry' else np.where(meta['prior_count'][te]>0,z,pr['total'])
            np.savez_compressed(out/f'{f}_{month}_w.npz',**param)
            cells.append(dict(f=f,month=month,tr=tr,te=te,check=check))
            for index,i in enumerate(te):
                records.append(dict(i=i,u=p.u[i],q=p.q[i],t=p.t[i],f=f,prior_i=meta['last'][i],miss=1-p.y[i],peer=base[i,1],
                      **{k:v[index] for k,v in pr.items()}))
        print('fold',f,len(records),flush=True)
    lines(out/'samples.jsonl',records);lines(out/'checks.jsonl',cells)
    summary={}
    if not small:
        records.sort(key=lambda x:x['i'])
        ids=np.array([x['i'] for x in records])
        assert np.array_equal(ids,p.i[meta['evaluate']])
        for sp in SPLITS:
            for name,sel in [('all',np.ones(p.N,bool)),('initial',p.observed),('repeated',~p.observed)]:
                rows0=[r for r in records if split(r['u'])==sp and sel[r['i']]]
                arr={k:np.array([r[k] for r in rows0]) for k in rows0[0]}
                prob={k:arr[k] for k in ('opportunity','total','retry')}
                cl=p.cluster[arr['i']];u=arr['u'];y=arr['miss']
                stats=describe(y,prob,u,arr['t'],arr['peer'],cl)
                stats['ci']=paired(u,cl,y,prob,[('total','opportunity'),('retry','total')])
                summary[sp+'_'+name]=stats
        save(out/'summary.json',summary)
    v=dict(smoke=small,n=len(records),fits=len(cells)*3,max_gradient=max(k['grad_max'] for r in cells for k in r['check'].values()),
            min_update=min(k['weight_change'] for r in cells for k in r['check'].values()))
    save(out/'verified.json',v);print(v)
