"""Reconcile all neural probabilities against the fixed manifest and the local linear models."""
from common import *
from panel import Panel
from score import load,ID
from estimates import paired,describe,holm
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
ARMS=('plain','gru','akt','semantic','math','fusion')
MAIN=[('gru','plain'),('akt','plain'),('semantic','akt'),('math','akt'),('fusion','semantic'),('fusion','math')]
OTHER=[('akt','gru'),('fusion','akt'),('fusion','legacy'),('fusion','total'),('plain','total'),('akt','legacy'),('semantic','legacy')]
NEG=[(a,a+'_'+t) for a in ARMS[1:] for t in ['rotate','other']]
def readpred(p,root,fs):
    all_=defaultdict(list);checks=[]
    for f in fs:
        fit,test=p.masks(f)
        for month in MONTHS:
            prefix=root/(str(read(root/'verified.json')['seed'])+f'_{f}_{month}_')
            data=read(Path(str(prefix)+'checks.json'))
            assert data['fold']==f and data['month']==month
            assert set(data['stats'])==set(ARMS)
            assert len({v['init'] for v in data['stats'].values()})==1
            checks.append(data)
            m=np.datetime64(month,'M').astype(int)
            with np.load(str(prefix)+'pred.npz') as z,np.load(str(prefix)+'samples.npz') as a:
                i=z['i'];j=z['donor'];k=j[j>=0]
                assert np.array_equal(i,p.i[test&p.A&(p.month==m)]) and np.array_equal(i,a['te'])
                assert np.array_equal(a['tr'],p.i[fit&p.observed&(p.month<m)])
                assert np.array_equal(a['donors'],np.unique(k))
                assert np.array_equal(z['y'],1-p.y[i])
                assert np.all(fit[k]&(p.t[k]<p.t[i[j>=0]])&(p.q[k]==p.q[i[j>=0]]))
                for key in z.files:
                    prob=z[key]
                    if key not in ('i','donor','y'):
                        ll=-np.log(np.where(z['y'],prob,1-prob)).mean()
                        assert abs(ll-data['check_loss'][key])<1.e-10
                    all_[key].append(prob)
    idx=np.argsort(np.concatenate(all_['i']))
    return {k:np.concatenate(v)[idx] for k,v in all_.items()},checks

def worker(args):
    out,srcs,sp,B=args
    p=Panel();train=sp=='train'
    fs=list(range(5)) if train else [5]
    d,pr,m=load(p,source('train01' if train else 'external01'),'A',sp)
    i,u,q,t,c,h,y=[d[k] for k in ID]
    keep={k:pr[k] for k in ('opportunity','total','tag','path','goal','legacy')}
    stats={};runs=[];checks=[]
    for root in srcs:
        seed=read(root/'verified.json')['seed']
        raw,events=readpred(p,root,fs)
        keep_i=np.isin(raw['i'],i)
        assert np.array_equal(raw.pop('i')[keep_i],i) and np.array_equal(raw.pop('y')[keep_i],y)
        prev=raw.pop('donor')[keep_i]
        if runs:assert np.array_equal(prev,donor)
        donor=prev
        probs={k:v[keep_i] for k,v in raw.items()}
        stats[str(seed)]=describe(y,probs,u,t,h,c)
        checks.extend(events)
        runs.append(probs)
    en={k:np.mean([r[k] for r in runs],axis=0) for k in runs[0]}
    z={**keep,**en}
    allstats=describe(y,z,u,t,h,c)
    for k in keep:
        ref=read(source('score01')/f'A_{sp}.json')
        assert abs(allstats['loss'][k]-ref['loss'][k])<1.e-11
    changed={}
    is_donor=donor>=0
    with np.load(source('features01')/'fold0.npz') as fr:
        mixed=fr['mixed']
    earlier=np.zeros(p.N,bool)
    for g in p.groups:
        matches=g[mixed[g]]
        if len(matches):earlier[g]=p.t[g]>p.t[matches].min()
    for k in ARMS:
        for typo,valid in [('rotate',earlier[i]),('other',is_donor)]:
            b=k+'_'+typo
            move=abs(z[k]-z[b])>1.e-7
            assert not np.any(move&~valid)
            changed[b]=dict(eligible=int(valid.sum()),eligible_users=len(set(u[valid])),changed=int(move.sum()),
                        changed_users=len(set(u[move])),share_all=move.mean(),share_valid=move.sum()/valid.sum())
    ci=paired(u,c,y,z,MAIN+OTHER+NEG,B)
    for metric in ('auc','loss'):
        holm(ci[metric],['-'.join(x) for x in MAIN])
        for a,b in MAIN+OTHER+NEG:
            tbl=allstats['within']['auc'] if metric=='auc' else allstats['loss']
            assert abs(ci[metric][a+'-'+b]['point']-(tbl[a]-tbl[b]))<1.e-10
    save(out/f'{sp}_ci.json',ci)
    save(out/f'{sp}.json',dict(ensemble=allstats,seeds=stats,changes=changed))
    np.savez_compressed(out/f'{sp}_samples.npz',**d,donor=donor,**z)
    flat=[v for e in checks for v in e['stats'].values()]
    summary=dict(split=sp,n=len(i),models=len(flat),steps=sum(v['steps'] for v in flat),first_delta=min(v['first']['first_weight_change'] for v in flat),
        max_gradient_error=max(v['first']['graderr'] for v in flat),min_delta=min(v['final_change'] for v in flat),
        checks=sum(v['visibility']['checked'] for v in flat),max_future=max(v['visibility']['future_error'] for v in flat),
        max_reversal=max(v['visibility']['reversed_error'] for v in flat),loss={k:allstats['loss'][k] for k in ARMS})
    return summary
def run(out,suffix='02',draws='5000'):
    folds=suffix.split('_') if '_' in suffix else [suffix]*3
    assert len(folds)==3
    roots=[source(f'seq_{seed}_{ext}') for seed,ext in zip((42,314,2026),folds)]
    meta=[read(r/'settings.json') for r in roots]
    if len(set(folds))>1:
        assert meta[1]==meta[2]==read(roots[0]/'reused.json')['original']
        assert {**meta[1],'code':{**meta[1]['code'],'deepfit.py':sha(HERE/'deepfit.py')}}==meta[0]
    else:assert all(v==meta[0] for v in meta)
    assert list(ARMS)==meta[0]['arms']
    for r in roots:
        for name,props in read(r/'status.json')['files'].items():checkfile(r/name,props['sha256'])
    checkfile(HERE/'estimates.py',read(source('score_check01')/'config.json')['code']['estimates.py'])
    sign(out,[r/'status.json' for r in [*roots,source('score01'),source('score_check01'),source('features01')]])
    save(out/'settings.json',dict(seeds=[42,314,2026],main=MAIN,remaining=OTHER,controls=NEG,draws=int(draws),mean='probabilities'))
    with ProcessPoolExecutor(3) as pool:
        res=list(pool.map(worker,[(out,roots,sp,int(draws)) for sp in SPLITS]))
    # Both external splits share the same external models.
    assert res[0]['models']+res[1]['models']==540 and res[2]['steps']==res[1]['steps']
    save(out/'summary.json',res)
    for z in res:print(z['split'],z['loss'])
