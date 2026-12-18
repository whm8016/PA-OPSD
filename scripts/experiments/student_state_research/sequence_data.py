"""Masked chronological sequences of simultaneous groups, plus static query features."""
from common import *
from features import X,P,H,A
from panel import Panel
from sklearn.preprocessing import StandardScaler
import torch as th
th.set_num_threads(1)
th.set_num_interop_threads(1)
BATCH=24;WIDTH=24;EPOCH=8
ARMS=('plain','gru','akt','semantic','math','fusion')
REPS=(42,314,2026)
def prepare(p,feature,donor,project,f,month):
    fit,test=p.masks(f);start=np.datetime64(month,'s').astype('int64')
    end=(np.datetime64(month,'M')+np.timedelta64(1,'M')).astype('datetime64[s]').astype('int64')
    tr=p.i[fit&p.observed&(p.t<start)]
    te=p.i[test&p.A&(p.t>=start)&(p.t<end)]
    assert len(te)>0 and p.t[tr].max()<p.t[te].min() and not set(p.u[tr])&set(p.u[te])
    with np.load(feature/f'fold{f}.npz') as z:
        base=z['base'];rotate=z['rot']
    with np.load(feature/'static0.npz') as z:static=z['public']
    with np.load(donor/f'fold{f}.npz') as z:other=z['path']
    with np.load(project/f'{f}_{month}.npz') as z:
        sem=z['z']
        assert np.array_equal(np.unique(p.q[tr]),z['ids'])
    num=np.column_stack((base,static))
    scaler=StandardScaler().fit(num[tr]);x=np.clip(scaler.transform(num),-5.,5.)*.2
    prob=np.clip(base[:,1],1e-6,1-1e-6)
    offset=np.log(prob)-np.log1p(-prob)
    def labels(q):
        item=p.bank[q]
        k=item['math'] if not item['partial'] else None
        return item['paths'],([] if not k else [k['operation']+'|op',k['condition']+'|condition',k['goal']+'|goal'])
    known=set(p.q[tr])
    mappings=[];sizes=[]
    for j in (0,1):
        vocab=sorted({a for q in known for a in labels(q)[j]})
        code={a:i+1 for i,a in enumerate(vocab)}
        size=max(len(labels(q)[j]) for q in p.bank)
        qmap=np.zeros((len(sem),size),dtype=np.int64)
        for q in p.bank:
            vs=[code.get(a,0) for a in labels(q)[j]]
            qmap[q,:len(vs)]=vs
        mappings.append(th.from_numpy(qmap));sizes.append(len(code)+1)
    # A donor is a snapshot of the train student's prefix at an earlier exposure to that same q.
    jt=other[te];active=jt>=0
    assert np.all(fit[jt[active]]&(p.t[jt[active]]<p.t[te[active]])&(p.q[jt[active]]==p.q[te[active]]))
    sets={'tr':tr,'te':te,'donors':np.unique(jt[active])}
    def batch(ids):
        arr=[]
        for uid in sorted(set(p.u[ids])):
            g=p.groups[uid-1]
            g=g[p.observed[g]&(p.t[g]<=p.t[ids[p.u[ids]==uid]].max())]
            arr.append(g)
        arr.sort(key=lambda a:len(a))
        batches=[]
        for k in range(0,len(arr),BATCH):
            gg=arr[k:k+BATCH]
            n=len(gg);length=max(map(len,gg))
            ix=np.full((n,length),-1,np.int64);token=np.zeros_like(ix);den=np.ones_like(ix)
            for j,g in enumerate(gg):
                ix[j,:len(g)]=g
                _,pos,ct=np.unique(p.t[g],return_inverse=True,return_counts=True)
                token[j,:len(g)]=pos+1
                den[j,:len(g)]=ct[pos]
            mask=np.isin(ix,ids)
            assert np.all(p.t[ix[mask]]<=p.t[ids].max())
            # Zero token: padding. Valid chronological batches start at one.
            safe=ix.clip(0)
            tensors=dict(idx=ix,token=token,inv=((token>0)/den).astype('float32'),grade=p.y[safe].astype('int64'),
               rotate=rotate[safe].astype('int64'),query=p.q[safe].astype('int64'),offset=offset[safe].astype('float32'),
               dense=x[safe].astype('float32'),mask=mask)
            batches.append({k:th.from_numpy(v) for k,v in tensors.items()})
        if batches:
            ids1=np.concatenate([z['idx'][z['mask']].numpy() for z in batches])
            assert np.array_equal(np.sort(ids1),ids)
        return batches
    batches={k:batch(ids) for k,ids in sets.items()}
    assets=(*mappings,th.from_numpy(sem))
    return sets,batches,assets,sizes,num.shape[1],other,scaler
