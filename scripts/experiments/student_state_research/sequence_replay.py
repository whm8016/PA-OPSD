"""Rebuild single-event inputs physically excluding every simultaneous sibling and later attempt."""
from common import *
from sequence_data import th,Panel,ARMS,prepare
from net import Recall
@th.no_grad()
def run(out):
    sources=[source(f'seq_{s}_{v}') for s,v in [(42,'03'),(314,'02'),(2026,'02')]]
    feat,donor,sem=[source(s) for s in ['features01','swap01','semantic01']]
    sign(out,[r/'status.json' for r in [*sources,feat,donor,sem,source('seqscore01')]])
    for r in sources:
        for file,val in read(r/'settings.json')['code'].items():
            if file!='deepfit.py':checkfile(HERE/file,val)
    p=Panel();rng=np.random.default_rng(SEED)
    weights=[];trials=[]
    with np.load(feat/'static0.npz') as data:public=data['public']
    for f in range(6):
        with np.load(feat/f'fold{f}.npz') as data:features=data['base'];rot=data['rot']
        with np.load(donor/f'fold{f}.npz') as data:other=data['path']
        raw=np.column_stack([features,public])
        for month in MONTHS:
            ids,batches,assets,sizes,num,who,scaler=prepare(p,feat,donor,sem,f,month)
            del batches
            te=ids['te'];batch=np.bincount(p.batches[p.observed])
            n=batch[p.batches[te]]
            chosen=list(rng.choice(te,4,replace=False))
            for mask in [other[te]>=0,n>1,n==n.max(),np.abs(features[te,1]-.5)<.1]:
                if mask.any():chosen.append(rng.choice(te[mask]))
            chosen=np.unique(chosen)
            for alias in sources:
                seed=read(alias/'verified.json')['seed']
                base=str(alias/f'{seed}_{f}_{month}_')
                with np.load(base+'params.npz') as params,np.load(base+'pred.npz') as pred:
                    assert np.array_equal(te,pred['i']) and np.array_equal(params['mean'],scaler.mean_)
                    assert np.array_equal(params['scale'],scaler.scale_)
                    def rebuild(i):
                        group=p.groups[p.u[i]-1]
                        before=group[(p.t[group]<p.t[i])&p.observed[group]]
                        sel=np.r_[before,i]
                        assert np.all(p.t[before]<p.t[i]) and np.all(p.u[before]==p.u[i])
                        time,token,n=np.unique(p.t[sel],return_inverse=True,return_counts=True)
                        value=np.clip((raw[sel]-params['mean'])/params['scale'],-5.,5.)*.2
                        x=np.clip(features[sel,1],1e-6,1-1e-6)
                        dense=dict(idx=sel,query=p.q[sel].astype('int64'),token=token+1,inv=(1/n[token]).astype('float32'),
                           grade=np.r_[p.y[before],0],rotate=np.r_[rot[before],0],dense=value.astype('float32'),
                           offset=(np.log(x)-np.log1p(-x)).astype('float32'))
                        # No response at the query is supplied. A zero here is only a placeholder.
                        return {k:th.as_tensor(v).unsqueeze(0) for k,v in dense.items()}
                    data={i:rebuild(i) for i in np.unique(np.r_[chosen,other[chosen]]) if i>=0}
                    for kind in ARMS:
                        model=Recall(kind,sizes,num)
                        state={k:th.from_numpy(params[kind+'__'+k]) for k in model.state_dict()}
                        model.load_state_dict(state,strict=True);model.eval()
                        errs=[]
                        for i in chosen:
                            x=data[i];j=np.searchsorted(te,i);k=other[i]
                            a,c=model(x,assets)
                            cr=model(x,assets,True)[1]
                            assert pred['donor'][j]==k
                            d=c.clone()
                            if k>=0:
                                assert p.u[k]!=p.u[i] and p.q[k]==p.q[i] and p.t[k]<p.t[i]
                                d[:,-1]=model(data[k],assets)[1][:,-1]
                            probs=[float((-model.predict(x,a,w)[0,-1]).sigmoid()) for w in (c,cr,d)]
                            expect=[float(pred[kind+s][j]) for s in ('','_rotate','_other')]
                            err=max(abs(a-b) for a,b in zip(probs,expect))
                            assert err<3e-6,(i,kind,err)
                            trials.append(dict(i=i,f=f,month=month,seed=seed,kind=kind,prefix=x['idx'].shape[1]-1,
                                removed_siblings=n[j]-1,donor=k,replay=probs,original=expect,error=err))
                            errs.append(err)
                        weights.append(dict(f=f,month=month,seed=seed,kind=kind,n=len(errs),worst=max(errs)))
        print(f,len(weights),flush=True)
    assert len(weights)==540
    lines(out/'samples.jsonl',trials);lines(out/'models.jsonl',weights)
    result=dict(models=len(weights),queries=len(trials),comparisons=3*len(trials),unique_events=len({t['i'] for t in trials}),
         multi=sum(bool(t['removed_siblings']) for t in trials),donors=sum(t['donor']>=0 for t in trials),max_absolute=max(t['error'] for t in trials))
    save(out/'verified.json',result);print(result)
