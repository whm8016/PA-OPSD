"""Pure public-card transform. Preserve B's correct records and backfill only unambiguous successes."""
from collections import Counter
from ...diagnoser_evidence.evidence import fields
from ..harness.shared_first import shared_first
from ..classifier_content import features,unpack
from .panel import *
import numpy as np

def fuse(cur,history,old,new,limit=3):
    assert 0<=limit<=3 and len(new)<=3
    now=fields(cur)
    counts=Counter(q(t) for t in history)
    for s in old+new:
        assert s in history and fields(s)['date']<now['date']
    a=[s for s in old if q(s)!=now['qid'] and counts[q(s)]==1 and fields(s)['result']=='正确']
    b=[s for s in new if q(s)!=now['qid']]
    good=[s for s in b if fields(s)['result']=='正确']
    return list(dict.fromkeys(shared_first(a,good)+a+b))[:limit]

def run(out):
    out.mkdir()
    root=BASE.parent
    p=root/'gold_evidence_first/inputs_v1'
    src=[p/'stage2.jsonl',p/'dev_prompts.jsonl',root/'harness_release_20261216_r2/public.jsonl']
    cohort=[dict(sample_id=x['sample_id'],messages=x['messages'][:2]) for f in src[:2] for x in rows(f)]
    assert len(cohort)==280 and len({x['sample_id'].split('||')[0] for x in cohort})==280
    for i,(x,y) in enumerate(zip(cohort,rows(src[2]),strict=True)):
        assert x['sample_id']==y['id']
        cur,h=unpack(x)
        assert len(h)==199
        a=features(cur,h,(np.empty(0),np.empty(0)))[1][H]
        b=[h[j-1] for j in y['positions']]
        assert b==split(y)[1][H]
        f=fuse(cur,h,a,b)
        arms={'old':a,'old3':a[:3],'new':b,'same':fuse(cur,h,a,b,len(b)),'fill':f}
        assert all(len(arms[k])<=3 for k in ['new','same','fill'])
        assert len(arms['same'])==len(b)
        assert all(q(t)!=q(cur) for t in b+f)
        add(out/'candidates.jsonl',dict(id=y['id'],group='stage' if i<140 else 'dev',qid=q(cur),
            positions={k:[h.index(s)+1 for s in v] for k,v in arms.items()},
            good=[j for j,t in enumerate(h,1) if fields(t)['result']=='正确']))
    write(out/'done.json',dict(api=0,entry=digest(__file__),inputs={str(f):digest(f) for f in src},
          hashes={'candidates.jsonl':digest(out/'candidates.jsonl')}))
    print('paired',len(cohort))
if __name__=='__main__':run(BASE/sys.argv[1])
