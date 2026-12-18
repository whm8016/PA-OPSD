"""Independent raw-row checks plus destructive-in-memory counterfactuals for visibility."""
from common import *
from panel import Panel,REL
from features import prior,stream,edge_values,P,X
from collections import defaultdict
from itertools import groupby
from math import log1p

def run(out,folder='features01'):
    root=source(folder);s=read(root/'settings.json')
    for k,h in s['files'].items():checkfile(HERE/k,h)
    p=Panel(s['lock']);e=source(s['folder'])
    sign(out,[p.lock/'status.json',e/'status.json',root/'status.json'])
    rng=np.random.default_rng(SEED)
    samples=[];maxdelta=0.;seen=0
    with np.load(root/'static0.npz') as a:counts=a['counts']
    # Different route from the feature generator. Verify actual values at both train and holdout queries.
    for f in range(6):
        fit,test=p.masks(f)
        with np.load(root/f'fold{f}.npz') as a:
            x=a['base'];F=a['F'];R=a['R'];src=a['src'];mu=a['mu'];rot=a['rot']
        indices=np.r_[*(rng.choice(np.flatnonzero(m),35,replace=False) for m in (p.observed&fit,p.A&test,p.Banchor&test,p.current&test,p.A&test&p.eligible))]
        first=p.i[p.observed&fit]
        for i in indices:
            u=p.u[i];q=p.q[i];tag=p.tag[i];t=p.t[i]
            valid=first[(p.u[first]!=u)&(p.t[first]<t)]
            topics=valid[p.tag[valid]==tag];same=valid[p.q[valid]==q]
            tp=(p.y[topics].sum()+8)/(len(topics)+10)
            qp=(p.y[same].sum()+6*tp)/(len(same)+6)
            j=src[i]
            assert (j==-1)==(len(same)==0)
            if j>=0:assert j in same and p.t[j]==p.t[same].max()
            vals=[log1p(len(same)),qp,log1p(len(topics)),tp]
            delta=float(np.abs(x[i,:4]-vals).max());assert delta<1e-12
            maxdelta=max(maxdelta,delta)
            ids=p.groups[u-1]
            past=ids[(p.t[ids]<t)&p.observed[ids]]
            assert abs((p.y[past].sum()+4)/(len(past)+5)-x[i,X.index('total')])<1e-12
            a=p.bank[q];routes=set(a['paths'])
            ds={k:defaultdict(list) for k in ('tag','path','op','cond','goal')}
            for h in past:
                b=p.bank[p.q[h]]
                if a['cluster']==b['cluster']:continue
                if b['last']==a['last']:ds['tag'][p.t[h]].append(h)
                if set(b['paths'])&routes:ds['path'][p.t[h]].append(h)
                if a['partial'] or b['partial'] or not a['math'] or not b['math']:continue
                m,n=a['math'],b['math']
                if m['operation']!=n['operation']:continue
                ds['op'][p.t[h]].append(h)
                if m['condition']!=n['condition']:continue
                ds['cond'][p.t[h]].append(h)
                if m['goal']==n['goal']!='many':ds['goal'][p.t[h]].append(h)
            for key,d in ds.items():
                k=REL.index(key)
                assert (sum(map(len,d.values())),len(d))==tuple(counts[i,k,:2])
                if d:assert p.t[counts[i,k,2]]==max(d)
                for mat,y in [(F,p.y),(R,rot)]:
                    vals=[(y[h]-mu[h]).mean() for _,h in sorted(d.items())]
                    rr=[sum(vals)/(len(vals)+4),sum(vals[-3:])/(min(3,len(vals))+3)]
                    delta=float(np.abs(mat[i,2*k:2*k+2]-rr).max())
                    assert delta<1e-12
                    maxdelta=max(maxdelta,delta)
                seen+=1
            samples.append(dict(f=f,i=i,u=u,q=int(q),t=int(t),held=bool(test[i]),peers=len(same),tag_peers=len(topics),prev=len(past)))
    lines(out/'samples.jsonl',samples)
    # Last fold includes all 420 for training. Corrupt every simultaneous and future feedback.
    def recalc(y):
        z,_=prior(p,fit,y);xx,mm,rr,mx=stream(p,y,z)
        a,b,*_=edge_values(p,e,REL,mm,rr,mx,y)
        return xx,a,b
    ix=np.flatnonzero(p.A&test)
    i=ix[len(ix)//2];t=p.t[i]
    y=p.y.copy();changed=p.observed&(p.t>=t);y[changed]=1-y[changed]
    assert (p.observed&(p.t==t)).sum()>0
    xx,ff,rr=recalc(y);keep=p.active&(p.t<=t)
    for a,b in [(xx,x),(ff,F),(rr,R)]:assert np.array_equal(a[keep],b[keep])
    assert not np.array_equal(xx[~keep],x[~keep])
    # Removing the entire learner from peer estimation must have zero effect on their own peer columns.
    y=p.y.copy();changed2=p.observed&((p.u==10)|test);y[changed2]=1-y[changed2]
    z,_=prior(p,fit,y)
    neutral=(p.u==10)
    assert np.array_equal(z[neutral],x[neutral,:len(P)])
    # All held-out learner labels may be permuted, training features and peers cannot change.
    y=p.y.copy();m=test&p.observed;y[m]=1-y[m]
    z,_=prior(p,fit,y)
    assert np.array_equal(z,x[:,:len(P)])
    xx,_,_,_=stream(p,rot,z)
    assert np.array_equal(xx,x)
    # Reverse file order inside timestamp blocks. Same-time feedback can only update the next block.
    groups=[np.concatenate([np.array(list(g))[::-1] for _,g in groupby(ids,key=p.t.__getitem__)]) for ids in p.groups]
    xx,_,_,_=stream(p,p.y,z,groups)
    err=float(abs(xx-x).max());assert err<1.e-11
    # Legacy direct duplicated a delay column; record evidence without editing old runs.
    legacy=[]
    for f in range(6):
        path=SRC/('stream01' if f<5 else 'external01')/f'fold{f}.npz'
        if not path.exists():continue
        with np.load(path) as npz:old=npz['features']
        legacy.append(dict(f=f,rows=len(old),same_delay=bool(np.array_equal(old[:,10],old[:,45]))))
    facts=dict(recomputed_rows=len(samples),independent_sets=seen,max_error=maxdelta,
       cutoff_event=i,same_time_n=int((p.observed&(p.t==t)).sum()),corrupted=int(changed.sum()),unchanged=int(keep.sum()),
       own_removed=10,held_flipped=int(m.sum()),same_batch_rotation_preserves_totals=True,reverse_order_maxdiff=err,
       old_delay=legacy,status='pass',api=0,gpu=False)
    save(out/'verified.json',facts);print(facts)
