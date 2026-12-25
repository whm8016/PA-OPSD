"""Exploratory, after P0. Look inside old claims, keeping the old continuation fixed."""
from . import *
from .stats import paired
import statistics,sys

def run(tag):
    d=R/tag;d.mkdir()
    spans={int(k):v for k,v in [l.split('\t') for l in (S/'spans.tsv').read_text('utf8').splitlines()]}
    src=R/'p0_full01/result/scores.jsonl'
    assert sha(src)==read(R/'probe01/verified.json')['scores']
    result=[]
    for x,y in zip(rows(R/'audit02/audit.jsonl'),rows(src),strict=True):
        if not x['correction']:continue
        i=x['i'];s=spans[i];neg=x['correction']['negative']
        assert neg.count(s)==1 and y['id']==x['id']
        start=neg.index(s);stop=start+len(s)
        t=engine().encode(neg,add_special_tokens=False)
        ids=[k for k,(l,r) in enumerate(t.offsets) if r>start and l<stop]
        vs=y['variants']
        assert ids and len(vs['A']['b']['score'])==len(t.ids)
        levels={c:statistics.mean(v['b']['score'][k] for k in ids) for c,v in vs.items()}
        result.append(dict(i=i,q=y['q'],kind=y['kind'],claim=s,ids=ids,avg=levels,first=y['split']))
    assert len(result)==len(spans)==29
    lines(d/'claims.jsonl',result)
    stats={}
    for k in ['HME','H','M']:
        xs=[x for x in result if x['kind'] in k]
        stats[k]={}
        for a,b in [('E','A'),('E','B'),('D','A')]:
            stats[k][a+'-'+b]=paired([z['q'] for z in xs],*[ [x['avg'][c] for x in xs] for c in (a,b) ])
    dump(d/'summary.json',stats)
    dump(d/'verified.json',dict(n=29,scores=sha(src),definition=sha(S/'spans.tsv'),source=sha(__file__),after_primary=True,api=0))
    for k,t in stats.items():print(k,t['E-A'],t['E-B'])
if __name__=='__main__':run(sys.argv[1])
