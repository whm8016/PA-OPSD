"""Check whether whole-second masking conservatively loses subsecond peer evidence."""
from common import *
from panel import Panel
from collections import defaultdict,Counter
def run(out,lock='lock01'):
    l=source(lock);p=Panel(lock,labels=False)
    sign(out,[l/'events.jsonl',l/'people.jsonl',l/'folds.jsonl'])
    raw=list(rows(l/'events.jsonl'))+list(rows(l/'people.jsonl'))
    us=np.array([a['t'] for a in raw],dtype='datetime64[us]').astype('int64')
    assert np.array_equal(us//10**6,p.t)
    assert np.unique(np.column_stack((p.u,p.t)),axis=0).shape[0]==np.unique(np.column_stack((p.u,us)),axis=0).shape[0]
    sec=defaultdict(set)
    for r in raw:sec[r['t'][:19]].add(r['t'])
    buckets=[k for k,v in sec.items() if len(v)>1]
    impacts=[];c=Counter()
    for f in range(6):
        fit,test=p.masks(f)
        for k in buckets:
            ids=p.i[(p.t==np.datetime64(k,'s').astype('int64'))&p.active]
            for i in ids:
                prior=ids[(us[ids]<us[i])&fit[ids]&p.observed[ids]&(p.u[ids]!=p.u[i])]
                for field,values in [('same_q',p.q),('same_last',p.tag)]:
                    h=prior[values[prior]==values[i]]
                    if len(h):
                        role='test' if test[i] else 'fit' if fit[i] else 'unused'
                        c[f'{field}_{role}']+=1
                        impacts.append(dict(fold=f,field=field,i=i,earlier=h,us=us[i],role=role))
    seconds=sorted(p.t[p.active])
    assert np.all(us[p.observed]//1000000==p.t[p.observed])
    lines(out/'samples.jsonl',(dict(sec=h,precisions=sorted(sec[h])) for h in buckets))
    save(out/'summary.json',dict(nbuckets=len(buckets),history_fractions=int((us[:p.n]%10**6!=0).sum()),
         current_fractions=int((us[p.n:]%10**6!=0).sum()),impacts=c,pairs=impacts,
         person_collisions=0,latest_gap_change_seconds_upper_bound=1,log1p_days_error_upper_bound=1/86400))
    print(len(buckets),c)
