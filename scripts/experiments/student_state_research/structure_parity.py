"""Audit vocabulary order, training-equivalent columns, solver output and per-event predictions."""
from common import *
def run(out,current='structure_fit02',earlier='structure_fit01'):
    roots=[source(k) for k in (earlier,current)]
    primary=[source('ms_train01'),source('ms_ext01')]
    sign(out,[z/'status.json' for z in [*roots,*primary]])
    groups=[];differences=[];details=[]
    for trial,root in enumerate(roots):
        for f in range(6):
            ref=primary[f==5]
            for c,d in zip(rows(ref/f'A_{f}_checks.jsonl'),rows(root/f'{f}_checks.jsonl'),strict=True):
                assert c['month']==d['month'] and c['train']==d['tr'] and c['test']==d['te']
                m=c['month']
                a,b=c['models']['path']['dropped'],d['checks']['route']['dropped']
                assert not any(k.startswith('personal:') for r in d['checks'].values() for k in r['dropped'])
                with np.load(ref/f'A_{f}_{m}_weights.npz') as z,np.load(root/f'{f}_{m}_weights.npz') as w:
                    v=z['features'][z['path_idx']]
                    new=w['names'][:len(w['route'])-1]
                    used=np.array([k not in b for k in new])
                    old=z['path_w'];aug=np.r_[w['route'][0],w['route'][1:][used]]
                    same=np.array_equal(v,new[used])
                    discrepancy=float(np.abs(old-aug).max()) if same else None
                    if trial:assert same and a==b
                    details.append(dict(run=root.name,fold=f,month=m,same_order=same,same_pruning=a==b,
                                        swapped=sorted(set(a)^set(b)),max_coefficient_difference=discrepancy))
            with np.load(ref/f'A_{f}_pred.npz') as a,np.load(root/f'{f}_pred.npz') as b:
                assert np.array_equal(a['i'],b['i']) and np.array_equal(a['y'],b['y']) and np.array_equal(a['peer'],b['peer'])
                diff=np.abs(a['path_refit']-b['route'])
                for k in np.flatnonzero(diff>1.e-5):
                    differences.append(dict(i=a['i'][k],fold=f,run=root.name,baseline=a['path_refit'][k],actual=b['route'][k],delta=diff[k]))
                groups.append(dict(run=root.name,fold=f,n=len(diff),max=diff.max(),over_1e5=int((diff>1e-5).sum()),over_1e4=int((diff>1e-4).sum())))
                if trial:assert diff.max()<1.e-5
    lines(out/'samples.jsonl',details);save(out/'differences.json',differences);save(out/'folds.json',groups)
    summary={r.name:dict(n=sum(x['n'] for x in groups if x['run']==r.name),max=max(x['max'] for x in groups if x['run']==r.name),
         above_1e4=sum(x['over_1e4'] for x in groups if x['run']==r.name),
         identical_order=sum(x['same_order'] for x in details if x['run']==r.name),
         identical_prune=sum(x['same_pruning'] for x in details if x['run']==r.name)) for r in roots}
    save(out/'verified.json',summary);print(summary)
