"""Offline sensitivity checks only; no changes to the frozen deployment."""
from .live import packet,diagnose,fields
from .live_data import SRC,V,D
from .live_gpu import ROOT,read,rows,dump,sha
from .cardpool import lines
from ..diagnosis_probe.offline import summary
from collections import Counter
import numpy as np,sys,joblib
from pathlib import Path
from threadpoolctl import threadpool_limits

def test(out):
    r=joblib.load(ROOT/'pool01/features.joblib')
    raw=rows(ROOT/'pool01/public.jsonl')
    assert [t['id'] for t in r]==[t['sample_id'] for t in raw]
    X=np.array([packet.router.qp.vector(t)[0] for t in raw],dtype=object)
    rawtrain=rows(SRC/'sft_memory_first.jsonl')
    y=np.array([packet.data.assistant_target(t)['diagnosis'] for t in rawtrain])
    values=np.array([packet.router.numeric(v) for v in X[:420]])
    strict=joblib.load(ROOT/'fit420a/diagnosis.joblib')
    original=(packet.router.qp.fit(X,y,np.arange(420),0,0),packet.router.fit_tree(values,y,2,16),strict[-1])
    pred=[]
    for i in range(420,560):
        t=r[i]
        opts={a+b:diagnose(v,m) for a,m in [('prefix_',original),('strict_',strict)]
              for b,v in [('prefix',X[i]),('strict',t['v'])]}
        pred.append(dict(id=t['id'],ties=199-len(t['h']),pred=opts))
    lines(out/'predictions.jsonl',pred)
    gold={t['sample_id']:t['target']['diagnosis'] for t in rows(SRC/'dev_references.jsonl')}
    truth=np.array([gold[t['id']] for t in pred])
    old={t['id']:t['prediction'] for t in rows(V/'ready01/inputs/dev.jsonl')}
    outputs={k:summary(truth,[r['pred'][k] for r in pred]) for k in pred[0]['pred']}
    print({k:s['correct'] for k,s in outputs.items()})
    print('diff old',sum(t['pred']['prefix_prefix']!=old[t['id']] for t in pred))
    dump(out/'diagnosis.json',outputs)
    cases=rows(ROOT/'score01/dev420.jsonl')
    ref={t['id']:t for t in rows(D/'analysis01/cases.jsonl')}
    # Paired bootstrap at the question level, never treat long histories as independent.
    groups=sorted(set(fields(t['current'])['qid'] for t in cases))
    ids=[groups.index(fields(t['current'])['qid']) for t in cases]
    weights=np.random.default_rng(42).multinomial(len(groups),np.ones(len(groups))/len(groups),10000)
    def agg(vals):return np.bincount(ids,weights=vals,minlength=len(groups))
    total=agg([len(t['prior']) for t in cases])
    assert total.sum()==85
    stats={}
    for arm,base in [('rank','legacy26'),('mix','old'),('retain','old'),('no_position','rank'),('rank','no_outcome')]:
        def hits(t,k):return set(t['prior'])&set(t['choices'][k])
        delta=agg([len(hits(t,arm))-len(hits(t,base)) for t in cases])
        boot=weights@delta/(weights@total)
        stats[arm+'-'+base]=[delta.sum()/85,*np.quantile(boot,[.025,.975])]
    linked={k:sum(bool(ref[t['id']]['gold_review'][q]) for t in cases for q in set(t['prior'])&set(t['choices'][k])) for k in cases[0]['choices']}
    dump(out/'paired.json',dict(bootstrap=stats,linked=linked))
    print(stats,linked)
    dump(out/'config.json',dict(seed=42,clusters=len(groups),diag=sha(out/'predictions.jsonl'),public=sha(ROOT/'pool01/public.jsonl'),refs=sha(D/'analysis01/cases.jsonl'),code=sha(Path(__file__))))
if __name__=='__main__':
    with threadpool_limits(1):test(Path(sys.argv[1]))
