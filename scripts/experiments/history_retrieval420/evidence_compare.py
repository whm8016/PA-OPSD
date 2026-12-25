"""Measure granularity loss, matched-budget retrieval, masked reference probes and natural links."""
from .evidence_card import levels,inspect,tree,fields
from .live_gpu import ROOT,sha,dump,read,rows
from .live import cc
from .official_implicit import mask
from .cardpool import lines
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np,sys

def run(out,build):
    d=out.parent/build
    paths=read(d/'bundle/paths.json')
    src=ROOT.parent/'harness_review_20261222_r1/measure01/dev.jsonl'
    cases=rows(src)
    raw={x['sample_id']:cc.unpack(x) for x in rows(ROOT/'pool01/dev.jsonl')}
    assert len(raw)==len(cases)==140
    dump(out/'config.json',dict(seed=42,api=0,code=sha(Path(__file__)),review=sha(src),binding=sha(d/'bundle/binding.json')))
    clusters=defaultdict(lambda:[0,0])
    score=Counter();detail=[];categories=Counter()
    for x,y,z in zip(cases,rows(d/'dev.jsonl'),rows(ROOT/'score01/dev420.jsonl'),strict=True):
        assert x['key']==y['id']==z['id']
        g=set(x['refs'])
        c=x['choices']
        k=len(c['compact'])
        assert k==len(c['recent_shared_correct'])==len(c['jaccard'])==len(c['last'])
        cur,h=raw[y['id']]
        main=[fields(h[i-1])['qid'] for i in y['audit']['primary']]
        assert main==c['compact']
        tiers=levels(cur,h,paths)[2]
        byq={fields(t)['qid']:tier for t,tier in zip(h,tiers)}
        tier={q:byq[q] for q in g}
        categories.update(tier.values())
        gap=len(g&set(main))-len(g&set(c['recent_shared_correct']))
        q=fields(cur)['qid']
        clusters[q][0]+=gap;clusters[q][1]+=len(g)
        score.update(refs=len(g),offers=k,win=gap>0,lose=gap<0,tie=gap==0)
        for name in ('last','jaccard','recent_shared_correct','compact'):
            score[name]+=len(set(c[name])&g)
        ans=inspect(mask(z['raw']),cur,h,y['positions'])
        old={t['q'] for t in ans['links']};new=old|{t['q'] for t in ans['review_candidates']}
        if g:
            score.update(mask_base=len(g&old),mask_base_other=len(old-g),mask_plus=len(g&new),mask_plus_other=len(new-g))
        detail.append(dict(i=x['i'],id=y['id'],current=q,gold=tier,main=main,delta=gap,masked=ans))
    lines(out/'dev.jsonl',detail)
    vals=np.array(list(clusters.values()))
    rng=np.random.default_rng(42)
    a,b=vals[rng.integers(len(vals),size=(10000,len(vals)))].sum(axis=1).T
    result=dict(score=score,tiers=categories,questions=len(vals),interval=np.quantile(a[b>0]/b[b>0],[.025,.975]).tolist())
    dump(out/'summary.json',result)
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
