"""Retrospective matched review count. Compare only after all raw generations are available."""
from .bank import *
from itertools import combinations
from statistics import mean
def choices(z):
    n=sum(x['rolling']=='lose' for x in z)
    if not n:return [[]]
    eligible=[x for x in z if x['previous']=='lose']
    assert len(eligible)>=n
    cutoff=sorted((x['body'] for x in eligible),reverse=True)[n-1]
    a=[x for x in eligible if x['body']>cutoff]
    rest=[x for x in eligible if x['body']==cutoff]
    return [a+list(sub) for sub in combinations(rest,n-len(a))]
def run(o):
    o.mkdir()
    z=rows(o.parent/'recency01/cases.jsonl')
    assert all(r['previous']==r['rolling'] and r['body']>r['n'] for r in z if r['hit'])
    result=[]
    for q in [None]+sorted({r['q'] for r in z}):
        v=[r for r in z if r['q']!=q]
        seq=[choices([r for r in v if r['cycle']==k]) for k in (2,3)]
        alt=[a+b for a in seq[0] for b in seq[1]]
        roll=[r for r in v if r['rolling']=='lose']
        assert all(len(t)==len(roll) for t in alt)
        def count(xs):return sum(r['actual']=='bad' for r in xs)
        rr=dict(exclude=q,n=len(roll),correct=count(roll),prefix_avg=mean(count(u) for u in alt),prefix_min=min(count(u) for u in alt),prefix_max=max(count(u) for u in alt))
        result.append(rr);add(o/'leave_out.jsonl',rr)
        if q is None:
            print(rr)
            assert len(alt)==1
            write(o/'selected.json',dict(rolling=roll,prefix=alt[0]))
    m=result[1:];v=[r['correct']-r['prefix_avg'] for r in m]
    summary=dict(complete=result[0],questions=len(m),better=sum(x>0 for x in v),tie=sum(x==0 for x in v),worse=sum(x<0 for x in v))
    print(summary)
    write(o/'summary.json',summary)
if __name__=='__main__':run(Path(sys.argv[1]))
