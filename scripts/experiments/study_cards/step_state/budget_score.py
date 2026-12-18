"""Joint resampling of the recovered improvement fraction; the ratio is not an information measure."""
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix
from .metrics import group,means,compare
from .results import groups
from .io import rows,lines,read,use,sha,write
from . import SEED

def fraction(data,B=5000,seed=SEED):
    u=group([x['u'] for x in data]);c=group([x['cluster'] for x in data])
    n,k=int(u.max()+1),int(c.max()+1)
    p=np.array([[x['p'][l] for l in ('P2','Tot','L')] for x in data])
    y=np.array([x['y'] for x in data])[:,None]
    loss=-np.log(np.where(y,p,1.-p))
    d=loss[:,:1]-loss[:,1:]
    rng=np.random.default_rng(seed)
    tot=csr_matrix((np.ones(len(data)),(u,c)),shape=(n,k))
    x=[csr_matrix((v,(u,c)),shape=(n,k)) for v in d.T]
    upright=means(d,u)
    arrays=[[],[],[]]
    for t in range(0,B,100):
        m=min(100,B-t)
        a=rng.multinomial(n,np.full(n,1./n),size=m).astype(float)
        b=rng.multinomial(k,np.full(k,1./k),size=m).astype(float)
        count=(tot@b.T).T;good=(count>0.)
        arrays[0].append(a@upright/n)
        for j,weight in enumerate((good,good*a),start=1):
            assert (weight.sum(1)>0).all()
            v=weight/weight.sum(1,keepdims=True)/np.maximum(1.,count)
            arrays[j].append(np.asarray([((mat@b.T).T*v).sum(1) for mat in x]).T)
    report={}
    for k,v in zip(['user','cluster','both'],arrays):
        a=np.concatenate(v)
        mask=a[:,1]>0
        score=a[mask,0]/a[mask,1]
        report[k]=dict(denom_nonpositive=int((~mask).sum()),ci=np.quantile(score,[.025,.975]).tolist(),
                       tot=np.quantile(a[:,0],[.025,.975]).tolist(),full=np.quantile(a[:,1],[.025,.975]).tolist())
    num,den=upright.mean(0)
    return dict(raw=float(num/den),tot=float(num),full=float(den),draws=B,**report)
def run(out,folder):
    meta=read(use(folder,'verified.json'))
    records=[e for f in meta['folds'] for e in rows(use(folder,f'batches{f}.jsonl'))]
    assert len(set((x['u'],x['t']) for x in records))==len(records)
    for name,data in groups(folder).items():
        abbr={'train':lambda u:u<=420,'stage':lambda u:420<u<=560,'dev':lambda u:560<u<=700}
        items=[a for a in records if abbr[name](a['u'])]
        counts={}
        for k,fn in [('all',lambda a:True),('single',lambda a:a['n']==1),('perfect',lambda a:a['n']>1 and a['k']==a['n']),
                     ('none',lambda a:a['n']>1 and a['k']==0),('mixed',lambda a:a['arrangements']>1)]:
            s=[a for a in items if fn(a)]
            counts[k]=dict(batches=len(s),people=len({x['u'] for x in s}),n=sum(x['n'] for x in s),
                      bits=float(sum(np.log2(x['arrangements']) for x in s)))
        assert sum(counts[k]['n'] for k in ['single','perfect','none','mixed'])==counts['all']['n']
        pairs=[('P2','P'),('Tot','P2'),('L','P2'),('L','Tot'),('L','Rot'),('TotPost','Tot'),('TotPost','L')]
        a=compare(data,pairs,3000)
        score=fraction(data)
        assert abs(score['tot']+a['delta']['Tot-P2']['point'])<1e-12
        assert abs(score['full']+a['delta']['L-P2']['point'])<1e-12
        write(out/(name+'.json'),dict(a,fraction=score,counts=counts))
        lines(out/(name+'_samples.jsonl'),[dict(i=r['i'],u=r['u'],mixed=r['mixed'],moved=r['moved']) for r in data])
        print(name,'n',a['n'],'P2',a['loss']['P2'],'ratio',score['raw'],'CI',score['both']['ci'],'mixed',counts['mixed'],flush=True)
    write(out/'checks.json',dict(pred=sha(use(folder,'predictions.jsonl')),seed=SEED,draws=5000,source=meta))
