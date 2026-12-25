"""Fixed-panel paired metrics. The cluster is the current problem, the estimand is per student."""
from collections import Counter
import numpy as np
from .checks import LEGEND
DIMS=['history','strategy','coherence','comprehension']
RATINGS=['content',*DIMS,'overall']
BINARY=['history_used','risk','certain','strict','uncertain','broad','direct','limit','not_stopped','no_record','has_negative','only_negative',
        'negative_target','wrong_credited','right_rejected','on_first','not_on_first','no_target','ambiguous_target',
        'high_history_with_risk','short','empty',*list(LEGEND)]
VARIABLES=[*RATINGS,'tokens','visible_tokens','prompt_tokens','records','tied',*BINARY]
def features(doc):
    m=doc['mark'];e=m['evidence'];f=m['flags']
    a=doc['card'];h=m['history'];r=m['risk'];u=('U' in f)
    assert not r or h
    outcomes={t.split('结果: ')[-1] for t in e}
    assert outcomes<={'正确','错误'}
    n_wrong=sum(t.endswith('错误') for t in a)
    assert all(t.endswith(('正确','错误')) for t in a)
    t=doc['tokens'];n=t-int(doc['stopped'])
    x={k:doc['scores'][k+'_score'] for k in DIMS+['overall']}
    assert all(isinstance(y,(int,float)) and 1<=y<=5 for y in x.values())
    x['content']=sum(x[k] for k in DIMS)/4
    x.update(tokens=t,visible_tokens=n,prompt_tokens=doc['prompt_len'],records=len(a),tied=doc['tied'],
             history_used=h,risk=r,certain=h and not r and not u,strict=bool(set(f)&set('RX')),uncertain=u,broad=r or u,
             direct='D' in f,limit=t==192,not_stopped=not doc['stopped'],no_record=not a,has_negative=n_wrong>0,
             only_negative=n_wrong>0 and n_wrong==len(a),negative_target=outcomes=={'错误'},
             wrong_credited='R' in f and outcomes=={'错误'},right_rejected='R' in f and outcomes=={'正确'},
             on_first=bool(a and a[0] in e and len(e)==1),not_on_first=bool(a and a[0] not in e and len(e)==1),
             no_target=h and not e,ambiguous_target=len(e)>1,high_history_with_risk=r and x['history']>=4,
             short=n<64,empty=not doc['content'].strip())
    assert 'R' not in f or len(outcomes)==1
    x.update({c:c in f for c in LEGEND})
    assert set(x)==set(VARIABLES)
    return x
def ratio(num,den):
    return num/den if den else None
def summary(items):
    n=len(items)
    count={k:int(sum(x[k] for x in items)) for k in BINARY}
    mean={k:sum(x[k] for x in items)/n for k in VARIABLES}
    per_citation={k:ratio(count[k],count['history_used']) for k in ('risk','certain','R','strict','uncertain','broad')}
    per_citation.update(wrong_credited_if_target_wrong=ratio(count['wrong_credited'],count['negative_target']),
        first_among_unique=ratio(count['on_first'],count['on_first']+count['not_on_first']))
    return dict(n=n,count=count,mean=mean,conditional=per_citation,
        sums={k:int(sum(x[k] for x in items)) for k in ['records','tied','tokens','visible_tokens','prompt_tokens']},
        history_by_risk={k:dict(Counter(x['history'] for x in items if x['risk']==k)) for k in [True,False]})
def paired(items,a='old',b='new',repeats=20000,seed=42):
    """One paired resample for all measures. Resample entire current-question groups, then pool persons."""
    av=[t['arms'][a]['metrics'] for t in items]
    bv=[t['arms'][b]['metrics'] for t in items]
    q,idx=np.unique([str(t['qid']) for t in items],return_inverse=True)
    diff=np.array([[v[k]-u[k] for k in VARIABLES] for u,v in zip(av,bv)],dtype=float)
    res={}
    if repeats:
        rng=np.random.default_rng(seed)
        counts=np.bincount(idx)
        totals=np.zeros((len(q),len(VARIABLES)),dtype=float)
        np.add.at(totals,idx,diff)
        weights=np.stack([np.bincount(s,minlength=len(q)) for s in rng.integers(len(q),size=(repeats,len(q)))])
        pool=weights@counts
        mat=(weights@totals)/pool[:,None]
        ci=np.quantile(mat,[.025,.975],axis=0)
        cond={}
        for k in ('risk','certain','R'):
            num=lambda arm,measure:weights@np.bincount(idx,weights=[float(x[measure]) for x in arm],minlength=len(q))
            aa=num(av,'history_used');bb=num(bv,'history_used')
            keep=(aa>0)&(bb>0)
            vals=num(bv,k)[keep]/bb[keep]-num(av,k)[keep]/aa[keep]
            cond[k]=dict(kept=int(keep.sum()),ci=np.quantile(vals,[.025,.975]).tolist() if len(vals) else None)
    for j,k in enumerate(VARIABLES):
        vals=diff[:,j]
        r=dict(delta=float(vals.mean()),up=int((vals>0).sum()),flat=int((vals==0).sum()),down=int((vals<0).sum()))
        if repeats:r['ci']=ci[:,j].tolist()
        if k in BINARY:
            r.update(both=int(sum(x[k] and y[k] for x,y in zip(av,bv))),neither=int(sum(not x[k] and not y[k] for x,y in zip(av,bv))))
            assert r['both']+r['neither']==r['flat']
        res[k]=r
    return dict(n=len(items),clusters=len(q),a=a,b=b,left=summary(av),right=summary(bv),metrics=res,conditional_ci=cond if repeats else None)
