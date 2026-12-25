"""What actually changed on the training pool? These are source examples, not held-out performance."""
from .common import *
from .ship import verify
from .equation import assess
from .stats import delta
from .training import SEEDS
from collections import Counter, defaultdict
import statistics

def run(out,*checks):
    views={}
    teacher={x['i']:x for x in rows(use('probe_check01','samples.jsonl')) if x['stochastic']}
    events=[];alignment=[]
    for name in checks:
        ok=read(use(name,'verified.json'))
        assert ok['mode']=='first' and ok['passed']
        p,r,s,d=verify(ok['folder'])
        seed=ok['trial']
        summary=ok['arms']
        assert seed not in views
        views[seed]=ok
        trace=rows(r/'updates.jsonl')
        kinds={}
        for x in trace:
            if x['arm']=='ce':continue
            for i,k in zip(x['i'],x['text']):
                kinds[x['arm'],i]=k
        allg=rows(use(name,'samples.jsonl'))
        got={(z['arm'],z['i']):z for z in allg}
        assert len(got)==3*119
        for i,x in teacher.items():
            q=x['q'];t=x['truth']
            entry=dict(i=i,q=q,u=x['u'],seed=seed,cluster=x['cluster'],body=x['body'],
                role=x['role'],truth=t,reference=x['reference'],draft=x['draft'],
                base=x['results']['P'],guide=x['results']['M'])
            for arm in ('ce','fixed','live'):
                entry[arm]=assess(got[arm,i]['raw'],t)
                if arm!='ce':entry[arm+'_sample']=assess(kinds[arm,i],t)
            events.append(entry)
        for arm in ['fixed','live']:
            tr=[x for x in trace if x['arm']==arm]
            vals=[a['cosine'] for a in tr if 'cosine' in a]
            alignment.append(dict(seed=seed,arm=arm,n=len(tr),mean_cos=statistics.mean(vals),negative=sum(x<0 for x in vals),
                kl_ratio=statistics.median(x['kl_grad']['norm']/x['ce_grad']['norm'] for x in tr),
                losses=[statistics.mean(a['kl']['loss'] for a in g) for g in [tr[:10],tr[-10:]]]))
    assert list(views)==list(SEEDS)
    assert len(events)==len(views)*119
    lines(out/'samples.jsonl',events)
    lines(out/'alignment.jsonl',alignment)
    names=['draft','base','guide','ce','fixed','live','live_sample','fixed_sample']
    counts={s:{k:sum(x[k]['correct'] for x in events if x['seed']==s) for k in names} for s in views}
    diff={k:delta(events,lambda x:x['live']['correct'],lambda x:x[k]['correct']) for k in names if k!='live'}
    write(out/'verified.json',dict(seeds=list(views),inputs=checks,counts=counts,difference=diff,alignment=alignment,
          divergence=[v['diff'] for v in views.values()],training=True,api=0))
    print(counts,diff['draft'],alignment)
