"""Leave whole question stems out of both feature scaling and active acquisition."""
from pathlib import Path
import sys
import numpy as np
from .fit import (ACQ,SEEDS,salt,features,extract_all,labels,solve,audit,knowledge,
                  select,rows,load,digest,dump,write,LABEL)

def run(out,small):
    out.mkdir();root=out.parent
    if not small:assert load(root/'cvprobe01/done.json')['entry']==digest(Path(__file__))
    tr=rows(root/'input01/train.jsonl')
    base,alt,y=labels(root)
    v,r,last=features(tr,extract_all(root/'encode01'))
    pair=np.arange(231).reshape(-1,3)
    b=pair[:,0].repeat(2);a=pair[:,1:].ravel()
    raw=v[a]-v[b];p=r[a]-r[b]
    stems=np.array([tr[j]['stem'] for j in a])
    length=np.array([len(t['text']) for t in tr])
    unique=sorted(set(stems),key=lambda x:salt(1216,x))
    assert len(unique)==74
    fold=np.array([unique.index(k)%5 for k in stems])
    assert (fold[::2]==fold[1::2]).all()
    logs=[];pred={}
    def setpred(name,seed,idx,vals):
        col=pred.setdefault((name,seed),np.full(len(y),np.nan))
        assert np.isnan(col[idx]).all()
        col[idx]=vals
    for f in range(1 if small else 5):
        t=np.flatnonzero(fold!=f);u=np.flatnonzero(fold==f)
        assert not set(stems[u])&set(stems[t])
        rms=np.sqrt(np.square(raw[t]).sum()/len(t))
        X=.5*raw/rms;K=X[t]@X[t].T
        distinct=stems[t,None]!=stems[None,t]
        def train(sel,seed,mode,epoch):
            observed=y[t[sel]]
            mean,cov,alpha=solve(K,sel,observed,p[t])
            check=audit(X[t],sel,p[t],observed,alpha)
            z=p[u]+X[u]@(X[t[sel]].T@alpha)
            name=mode+'_'+str(epoch) if epoch else mode
            setpred(name,seed,u,z)
            logs.append(dict(fold=f,seed=seed,key=name,idx=t[sel].tolist(),rms=float(rms),check=check))
            return mean,cov
        for seed in SEEDS[:1] if small else SEEDS:
            order=np.random.default_rng(seed).permutation(len(t)).tolist()
            random=np.empty(len(t));random[order]=-np.arange(len(t))
            ref=[]
            for mode in ACQ:
                sel=[]
                for epoch in range(3):
                    left=[j for j in order if j//2 not in {k//2 for k in sel}]
                    rank=random
                    if epoch:
                        mask=distinct&np.isin(np.arange(len(t)),left)[None,:]
                        kg=knowledge(mean,cov,mask)
                        if epoch==1:fixed=kg.copy();m0=mean.copy()
                        rank=dict(adaptive=kg,frozen=fixed,geometry=knowledge(m0,cov,mask),
                                  variance=np.diag(cov),random=random,reverse=-kg,short_train=-length[a[t]])[mode]
                    sel.extend(select(left,rank,12))
                    if mode=='adaptive':ref.append(sel.copy())
                    if epoch==0 or (epoch==1 and mode in ['frozen','geometry']):assert sel==ref[epoch]
                    assert len(set(t[sel]//2))==12*(epoch+1)
                    mean,cov=train(sel,seed,mode,epoch+1)
        train(list(range(len(t))),0,'full',0)
        for name,val in [('prm',p),('last',last[a]-last[b]),('short',length[b]-length[a]),('keep',np.zeros(len(a)))]:
            setpred(name,0,u,val[u])
    write(out/'fits.jsonl',logs)
    take=np.flatnonzero(fold==0) if small else np.arange(154)
    lab=np.column_stack((base,alt.reshape(-1,2)))[take[::2]//2]
    measurement=[];summary={}
    for (name,seed),d in pred.items():
        z=d[take];assert np.isfinite(z).all()
        winner=np.argmax(np.column_stack((np.zeros(len(lab)),z.reshape(-1,2))),axis=1)
        result=lab[np.arange(len(lab)),winner]
        gt=y[take];hit=(gt*z>0)+.5*(z==0)
        values=[float(hit[gt!=0].sum()),float(((z-gt)**2).mean()),float(result.sum()),float((winner!=0).sum())]
        summary.setdefault(name,[]).append(values)
        measurement.append(dict(method=name,seed=seed,values=values,pred=z.tolist(),pick=winner.tolist()))
    write(out/'predictions.jsonl',measurement)
    result={k:np.mean(z,axis=0).tolist() for k,z in summary.items()}
    for k,row in result.items():
        if k in ['short','last']:row[1]=None
        if k in ['keep','prm','last','short','full'] or k.endswith('_3'):print(k,row)
    dump(out/'done.json',dict(entry=digest(Path(__file__)),plan=digest(root/'折外约定.md'),labels=digest(LABEL),
        fold=fold.tolist(),idx=take.tolist(),targets=y[take].tolist(),diff=int((y[take]!=0).sum()),
        count=len(logs),maxgrad=max(z['check']['grad_end'] for z in logs),
        summary=result,cols=['hits_half_ties','mse','valid','changed'],hashes={z.name:digest(z) for z in out.iterdir()}))
if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ['small','full']
    run(Path(sys.argv[1]),sys.argv[2]=='small')
