"""Compute threshold sensitivity without touching predictions or learned weights."""
from .mechanism import stats
from .pack import *
def run(out):
    out.mkdir()
    s=BASE/'timeaudit02'
    assert verify(s)['n']==1680
    records=read(s/'all.jsonl')
    group=[('uniform','sft420'),('joint314','sft314')]
    q=[t['q'] for t in records]
    summary={}
    for key in ['stale','week','month']:
        def hit(v):
            return int(v['hit'] and not v[key])
        counts={k:sum(hit(t[k]) for t in records) for pair in group for k in pair}
        delta=[.5*sum(hit(t[a])-hit(t[b]) for a,b in group) for t in records]
        summary[key]=dict(counts=counts,stat=stats(delta,q))
        print(key,summary[key])
    assert summary['stale']['stat']==load(BASE/'clock02/stats.json')['delta']['clean']
    allcase=read(BASE/'clock02/scores.jsonl')
    scores={}
    for arm in sorted({x['arm'] for x in allcase}):
        subset=[x for x in allcase if x['arm']==arm and x['stale']]
        vals=Counter(x['score']['history_score'] if x['score'] else 'missing' for x in subset)
        scores[arm]=dict(n=len(subset),hist=vals)
    save(out/'results.json',dict(source=sha(s/'done.json'),code=sha(Path(__file__)),api=0,summary=summary,scores=scores))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1])
