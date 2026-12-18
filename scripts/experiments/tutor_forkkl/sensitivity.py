"""Post hoc robustness of the original paired result to review disagreements."""
import sys
from fractions import Fraction
from collections import Counter
from itertools import product
from .evaluate import Path,read,rows,write,add,digest,equal_question,PAIRS,NAMES

def run(o):
    b=o.parent
    data={}
    for name,file in [('report01','all.jsonl'),('math01','math.jsonl')]:
        folder=b/name
        assert digest(folder/file)==read(folder/'summary.json')['sha']
        a=rows(folder/file)
        data[name]={(x['name'],x['i']):x for x in a}
        assert len(data[name])==len(a)==192
    view=data['report01']
    people=sorted(i for k,i in view if k=='plain')
    assert len(people)==48
    o.mkdir()
    for k,x in view.items():
        y=data['math01'][k]
        assert all(x[m]==y[m] for m in ('text','j','q','key'))
        x['veto']=x['checked'] and not (y['m'] or y['d'])
        x['strict']=x['veto'] and not y['u']
        if x['checked'] and not x['strict']:
            add(o/'disputed.jsonl',dict(name=k[0],i=k[1],j=y['j'],m=y['m'],d=y['d'],u=y['u'],reason=x['reason'],text=x['text']))
    result={}
    for metric in ('checked','veto','strict'):
        stats={}
        for k in NAMES:
            a=[view[k,i] for i in people]
            stats[k]=dict(n=sum(x[metric] for x in a),macro=equal_question([(x['q'],x[metric]) for x in a])['gain'])
        for k,l in PAIRS:
            pairs=[(view[k,i],view[l,i]) for i in people]
            assert all(x['q']==y['q'] for x,y in pairs)
            ds=[(x['q'],int(x[metric])-int(y[metric])) for x,y in pairs]
            counts=Counter(q for q,v in ds)
            delta=[sum(Fraction(v,counts[q]) for s,v in ds if s==q) for q in sorted(counts)]
            diffs=equal_question(ds)
            assert len(delta)==22 and abs(float(sum(delta)/22)-diffs['gain'])<1e-12
            diffs['loo']=[float((sum(delta)-v)/21) for v in (max(delta),min(delta))]
            if metric=='checked':
                vs=[v for v in delta if v]
                exact=sum(abs(sum(a*d for a,d in zip(signs,vs)))>=abs(sum(vs)) for signs in product([-1,1],repeat=len(vs)))/2**len(vs)
                assert exact==diffs['p']==read(b/'report01/summary.json')['comparisons'][k+'-'+l]['checked']['p']
            stats[k+'-'+l]=diffs
        result[metric]=stats
        print(metric,[(k,stats[k]['n'],round(stats[k]['macro'],4)) for k in NAMES],stats['live-fixed'])
    write(o/'summary.json',result)
if __name__=='__main__':run(Path(sys.argv[1]))
