"""Sensitivity analysis using original fractional timestamps for all peer evidence."""
from common import *
from panel import Panel,REL
from features import prior,stream,edge_values,public,opp,X
from swap import select,GROUPS
from concurrent.futures import ProcessPoolExecutor

class Precise(Panel):
    def __init__(self,folder='lock01',labels=True):
        super().__init__(folder,labels)
        raw=[v['t'] for v in rows(self.lock/'events.jsonl')]+[z['t'] for z in self.people]
        ts=np.array(raw,dtype='datetime64[us]').astype(np.int64)
        assert (ts//10**6==self.t).all() and not np.any(ts%1000)
        self.t=ts/1e6
        assert np.array_equal(np.rint(self.t*1e6).astype('int64'),ts)
        self.order=np.lexsort((self.i,self.t))
        # No person has distinct batches in the same second, as verified before this run.
        assert all(len(np.unique(self.t[g]))==len(np.unique(self.batches[g])) for g in self.groups)
def worker(args):
    out,f,old,root=args
    p=Precise();fit,test=p.masks(f)
    z,src=prior(p,fit,p.y)
    x,mu,rot,mixed=stream(p,p.y,z)
    F,R,c,valid,moved=edge_values(p,root,REL,mu,rot,mixed,p.y)
    if f in (0,5):
        np.savez_compressed(out/f'static{f}.npz',public=public(p),counts=c,opp=opp(p,c),valid=valid,moved=moved)
    np.savez_compressed(out/f'fold{f}.npz',base=x,mu=mu,F=F,R=R,src=src,rot=rot,mixed=mixed)
    hits=select(p,fit,test,c[:,:,1],x[:,X.index('total')])
    np.savez_compressed(out/f'donors{f}.npz',**hits)
    with np.load(old/f'fold{f}.npz') as a:
        u=a['base'];assert np.array_equal(a['rot'],rot)
    # Independently recompute all peer counts and both shrinkage levels for every changed query.
    affected=p.i[p.active&np.any(abs(x[:,:4]-u[:,:4])>1e-13,axis=1)]
    ids=np.unique(np.r_[affected,np.random.default_rng(SEED+f).choice(p.i[test&p.A],50,replace=False)])
    for i in ids:
        ok=p.observed&fit&(p.t<p.t[i])&(p.u!=p.u[i])
        qids=p.i[ok&(p.q==p.q[i])];tags=p.i[ok&(p.tag==p.tag[i])]
        m=(sum(map(int,p.y[tags]))+8)/(len(tags)+10)
        rate=(p.y[qids].sum()+6*m)/(len(qids)+6)
        assert np.allclose(x[i,:4],[np.log1p(len(qids)),rate,np.log1p(len(tags)),m],rtol=0,atol=1e-12)
    for name,h in hits.items():
        ix=p.i[h>=0];j=h[ix]
        assert np.all(fit[j]&test[ix]&(p.t[j]<p.t[ix])&(p.q[j]==p.q[ix]))
    return dict(fold=f,changed=affected,changed_eval=int(np.sum(p.A[affected]&test[affected])),checked=ids,
             max_peer_delta=float(abs(x[:,1]-u[:,1]).max()),max_eval_peer_delta=float(abs(x[p.A&test,1]-u[p.A&test,1]).max()))
def run(out,mode='smoke',ref='',old='features01',folder='edges01'):
    assert mode in ('smoke','full')
    src=source(old);root=source(folder)
    sign(out,[src/'status.json',root/'status.json',source('time_check01')/'summary.json'])
    assert read(source('time_check01')/'summary.json')['person_collisions']==0
    info=read(src/'settings.json')
    for k,v in info['files'].items():checkfile(HERE/k,v)
    info.update(precision='original milliseconds',extended_code=sha(HERE/'precise.py'),donor_code=sha(HERE/'swap.py'))
    save(out/'settings.json',info)
    if mode=='full':
        assert read(source(ref)/'settings.json')==info
        with ProcessPoolExecutor(2) as pool:
            res=list(pool.map(worker,[(out,f,src,root) for f in range(6)]))
        for name in ['fold0.npz','donors0.npz','static0.npz']:assert sha(out/name)==sha(source(ref)/name)
        assert sha(out/'static5.npz')==sha(out/'static0.npz')
    else:res=[worker((out,0,src,root))]
    lines(out/'samples.jsonl',res)
    signature=dict(mode=mode,changed_test=sum(e['changed_eval'] for e in res),checked=sum(len(e['checked']) for e in res),
        max_change=max(e['max_eval_peer_delta'] for e in res))
    save(out/'verified.json',signature);print(signature)
