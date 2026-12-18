"""Observed paired losses and conditional worst-case certificates are different results."""
import numpy as np
from .metrics import compare
from .results import groups
from .io import rows,lines,sha,read,write,use
from .envelope import kl
from . import SEED

def stat(data,reps):
    def get(k):return np.array([e[k] for e in data])
    a=get('lo');b=get('hi');p=get('actual');c=get('center');m=get('mixed')
    worst=get('radius')
    assert np.all(a<=b) and np.all((a-1e-10<=p)&(b+1.e-10>=p))
    assert np.max(b[~m]-a[~m],initial=0)<1e-9
    assert np.all(kl(p,c)<=worst+1.e-9)
    assert np.max(abs(kl(a,c)-kl(b,c)))<1e-8
    def size(z):
        return dict(mean=float(z.mean()),maximum=float(z.max()),pct=np.quantile(z,[.05,.25,.5,.75,.90,.95,.99]).tolist())
    d=compare(data,[('Center','L'),('Center','Tot'),('Average','Center'),('L','Tot')],reps)
    ranges={}
    for cut in (.5,.7,.8):
        read=(a<cut)&(b>=cut)
        assert not np.any((np.where(read,p,c)>=cut)!=(p>=cut))
        ranges[str(cut)]=dict(read=int(read.sum()),coverage=float(1.-read.mean()),disagree=int(((p>=cut)!=(c>=cut)).sum()),
            rate=float((p>=cut).mean()))
    d.update(uncertainty=size(b-a),radius=size(worst),real_kl=size(kl(p,c)),mixed=int(m.sum()),
       variable=int(((b-a)>1.e-10).sum()),different_leaf_successes=int((get('nstates')>1).sum()),max_i=int(get('i')[np.argmax(b-a)]),
       thresholds=ranges)
    return d

def run(out,base):
    spec=read(use(base,'verified.json'))
    manifest=[]
    for name,allrows in groups(base).items():
        z=stat(allrows,3000)
        extra={k:stat([e for e in allrows if f(e)],1500) for k,f in [
          ('mixed',lambda e:e['mixed']),('vary_leaf',lambda e:e['nstates']>1),
          ('cross',lambda e:e['lo']<.5<=e['hi'])]}
        write(out/(name+'.json'),z);write(out/(name+'_sub.json'),extra)
        print(name,z['n'],z['loss'],z['uncertainty'],z['thresholds']['0.5'],flush=True)
        manifest.extend([dict(i=e['i'],u=e['u'],fold=e['fold']) for e in allrows])
    lines(out/'samples.jsonl',manifest)
    write(out/'checks.json',dict(source=sha(use(base,'predictions.jsonl')),spec=spec,draws=3000,auxiliary=1500,seed=SEED,api=0))
