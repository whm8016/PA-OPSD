"""Find a strict past donor on the same question. Never match on grades at target or outcomes."""
from common import *
from panel import Panel,REL
from features import X
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

SINGLE={'tag':('tag',),'path':('path',),'content':('content',),'op':('op',),'cond':('cond','moved'),
        'goal':('goal','changed','many'),'cond_one':('cond',),'goal_one':('goal',)}
EXTRA={'path_all':('tag','path'),'op_all':('tag','path','op'),
       'cond_all':('tag','path','op','cond','moved'),'goal_all':('tag','path','op','cond','moved','goal','changed','many')}
GROUPS={**SINGLE,**EXTRA}
def select(p,fit,test,cnt,rate,groups=GROUPS):
    # All training snapshots per q are sorted; ties resolved by global index. A/B use only holdout rows.
    block=defaultdict(list)
    for j in p.order[fit[p.order]&p.observed[p.order]]:block[int(p.q[j])].append(j)
    block={q:np.array(z,np.int32) for q,z in block.items()}
    channels={k:[REL.index(r) for r in names] for k,names in groups.items()}
    hits={k:np.full(p.N,-1,np.int32) for k in groups}
    for i in p.i[test&p.A]:
        pool=block.get(int(p.q[i]))
        if pool is None:continue
        pool=pool[p.t[pool]<p.t[i]]
        if not len(pool):continue
        d=np.abs(rate[pool]-rate[i]);ok=d<=.05
        if not ok.any():continue
        pool=pool[ok];d=d[ok];pool=pool[np.lexsort((pool,-p.t[pool],d))]
        eq=cnt[pool]==cnt[i]
        for k,cc in channels.items():
            if not any(cnt[i,j] for j in cc):continue
            ok=eq[:,cc[0]].copy()
            for c in cc[1:]:ok&=eq[:,c]
            h=np.flatnonzero(ok)
            if len(h):hits[k][i]=pool[h[0]]
    return hits

def worker(arg):
    out,lock,folder,f=arg
    p=Panel(lock);fit,test=p.masks(f);root=source(folder)
    with np.load(root/'static0.npz') as a:cnt=a['counts'][:,:,1]
    with np.load(root/f'fold{f}.npz') as a:rate=a['base'][:,X.index('total')]
    hits=select(p,fit,test,cnt,rate)
    info={}
    for k,w in hits.items():
        i=p.i[w>=0];j=w[i];cc=[REL.index(t) for t in GROUPS[k]]
        assert np.all((p.q[i]==p.q[j])&(p.t[j]<p.t[i])&fit[j]&test[i]&(p.u[i]!=p.u[j]))
        assert np.all(np.abs(rate[j]-rate[i])<=.05) and np.all(cnt[i][:,cc]==cnt[j][:,cc]) and np.all(cnt[i][:,cc].sum(1)>0)
        info[k]=dict(n=len(i),people=len(set(p.u[i])),mean_gap=float(np.abs(rate[i]-rate[j]).mean()) if len(i) else None)
    # Exhaustive choice for a fixed set, independent of the vectorized key masks.
    rng=np.random.default_rng(SEED+f)
    for i in rng.choice(p.i[test&p.A],50,replace=False):
        pool=np.flatnonzero(p.observed&fit&(p.q==p.q[i])&(p.t<p.t[i]))
        for name in ('path','cond','goal_all'):
            cc=[REL.index(r) for r in GROUPS[name]]
            allowed=[j for j in pool if abs(rate[j]-rate[i])<=.05 and np.array_equal(cnt[j,cc],cnt[i,cc]) and cnt[i,cc].sum()>0]
            ref=min(allowed,key=lambda j:(abs(rate[j]-rate[i]),-p.t[j],j)) if allowed else -1
            assert hits[name][i]==ref
    np.savez_compressed(out/f'fold{f}.npz',**hits)
    return dict(fold=f,checks=150,matched=info)
def run(out,folder='features01',audit='audit_inputs01'):
    root=source(folder);s=read(root/'settings.json')
    assert read(source(audit)/'verified.json')['status']=='pass'
    sign(out,[root/'status.json',source(audit)/'verified.json'])
    save(out/'settings.json',dict(groups=GROUPS,caliper=.05,order=['min_abs_delta','latest','lowest_i'],folder=folder))
    with ProcessPoolExecutor(3) as pool:
        res=list(pool.map(worker,[(out,s['lock'],folder,f) for f in range(6)]))
    lines(out/'samples.jsonl',res);print([x['matched']['path'] for x in res])
