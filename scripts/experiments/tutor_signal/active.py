"""Replay a finite pool of supervised reviews; no student or dev labels enter acquisition."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_extraction import DictVectorizer
from ..tutor_handoff.pack import rows,load,dump,write,digest,salt,LAB
from ..tutor_patch.clean import screened
from ..tutor_patch.stable import featurize
from .score import V,Z

SEEDS=(1216,42,314,2718,2026)
POLICIES=('live','frozen','random','long','length','all')
def visible(r):
    return {k:r[k] for k in ('q','stem','t','i','ends')}

def covariates(r,kind):
    out=[]
    for j in range(1,len(r['ends'])+1):
        z=featurize(r,j,kind)
        del z['end'],z['fraction']
        out.append(z)
    return out

def hazard(z):
    h=expit(z)
    survival=np.cumprod(1-h)
    mass=h*np.r_[1.,survival[:-1]]
    none=float(survival[-1])
    assert abs(mass.sum()+none-1.)<1e-10
    return dict(p=mass.tolist(),h=h.tolist(),none=none,missing=float(1-none-max(mass)))

def design(matrix,e):
    n=e or matrix.shape[0]
    assert 0<=e<=matrix.shape[0]
    y=np.zeros(n)
    if e:y[-1]=1.
    return matrix[:n],y

def objective(w,x,y):
    z=x@w-2
    return float(np.logaddexp(0.,z).sum()-z@y+.5*(w@w)),x.T@(expit(z)-y)+w

def fit(train,tags,chosen):
    from scipy.sparse import vstack
    xs,ys=zip(*(design(train[j],tags[j]) for j in chosen))
    x=vstack(xs).tocsr();y=np.concatenate(ys)
    f=lambda u:objective(u,x,y)
    w=np.zeros(x.shape[1])
    l,g=f(w);n=np.linalg.norm(g)
    d=g/n*1e-5
    check=(f(d)[0]-f(-d)[0])/2e-5
    assert abs(n-check)<1e-6
    opt=minimize(f,w,method='L-BFGS-B',jac=True,options={'ftol':1e-13,'maxiter':500,'gtol':1e-8})
    assert opt.success and opt.fun<l and np.linalg.norm(opt.x)>0
    return opt.x,dict(before=l,after=float(opt.fun),norm=float(n),numeric=float(check),delta=float(np.linalg.norm(opt.x)),
                      steps=opt.nit,sentences=len(y),positives=int(y.sum()),residual=float(np.linalg.norm(opt.jac)))

def acquire(available,kind,baseline,current,texts):
    if kind=='random':return available[:12]
    if kind=='long':return sorted(available,key=lambda j:-len(texts[j]['t']))[:12]
    ranking=baseline if kind=='frozen' else current
    return sorted(available,key=lambda j:-ranking[j]['missing'])[:12]

def run(out,small):
    out.mkdir()
    tr=screened(V/'pack02','train')
    assert len(tr)==len(set(x['q'] for x in tr))==77
    tags=[x['e'] for x in tr]; assert sum(bool(t) for t in tags)==43
    train=list(map(visible,tr))
    dev=[dict(arm=x['arm'],**visible(x)) for x in rows(V/'pack02/all.jsonl') if not x['image']]
    assert len(dev)==172 and not set(x['q'] for x in tr)&set(x['q'] for x in dev)
    assert len({x['i'] for x in train})==77
    archive=load(V/'pack02/lock.json')
    table=[];events=[];weights={}
    for kind in ('rich','len'):
        features=[covariates(r,kind) for r in train+dev]
        vec=DictVectorizer().fit([z for group in features[:len(train)] for z in group])
        dump(out/(kind+'.json'),vec.get_feature_names_out().tolist())
        x=[vec.transform(z) for z in features]
        for seed in SEEDS[:1 if small else 5]:
            indices=np.random.default_rng(seed).permutation(len(train)).tolist()
            for policy in POLICIES:
                if (policy=='length')!=(kind=='len') or (policy=='all' and seed!=SEEDS[0]):continue
                chosen=[];first=None;now=None
                for epoch in range(1 if small or policy=='all' else 3):
                    remaining=[j for j in indices if j not in chosen]
                    if policy=='all':add=sorted(remaining)
                    elif not epoch:add=remaining[:12]
                    else:add=acquire(remaining,policy,first,now,train)
                    chosen+=add
                    assert len(set(chosen))==len(chosen)
                    key=f'{policy}_{seed}_{epoch+1}'
                    w,stats=fit(x,tags,chosen)
                    weights[key]=w
                    now=[hazard(m@w-2.) for m in x[:77]]
                    if first is None:first=now
                    events.append(dict(key=key,selection=add,reviewed=chosen.copy(),fit=stats,train_risk=[p['missing'] for p in now]))
                    for r,m in zip(dev,x[77:],strict=True):
                        table.append(dict(key=key,arm=r['arm'],i=r['i'],q=r['q'],**hazard(m@w-2.)))
    for seed in SEEDS[:1 if small else 5]:
        for k in range(1,2 if small else 3):
            assert np.array_equal(weights[f'live_{seed}_{k}'],weights[f'frozen_{seed}_{k}'])
    if not small:
        short=np.load(out.parent/'pilot01/heads.npz')
        assert all(np.array_equal(short[k],weights[k]) for k in short)
    np.savez_compressed(out/'heads.npz',**weights)
    write(out/'decisions.jsonl',table);write(out/'rounds.jsonl',events)
    write(out/'train.jsonl',[dict(j=j,**r,e=tags[j]) for j,r in enumerate(train)])
    fs=[V/'pack02/train.jsonl',V/'pack02/all.jsonl',LAB/'train.txt',Path(__file__),Path(featurize.__code__.co_filename),out.parent/'选样约定.md',*out.iterdir()]
    dump(out/'lock.json',{str(f):digest(f) for f in fs})
    print(len(table),len(events),events[0]['fit'])

if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ('small','full')
    run(Path(sys.argv[1]),sys.argv[2]=='small')
