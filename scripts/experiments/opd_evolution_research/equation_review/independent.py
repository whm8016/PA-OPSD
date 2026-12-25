"""Secondary numerical audit, including subgroups with and without parseable equation drafts."""
from .common import *
from .controls import at
from .equation import clean,Unsupported
from collections import defaultdict,Counter
from fractions import Fraction
import numpy as np

def audit(v,x):
    if not v['parsed']:return 0
    text=clean(v['raw'])
    ok=at(text,x)==0 and at(text,x+1)!=0 and at(text,x-1)!=0
    assert bool(ok and not v['solved'])==v['correct'],(text,x,v)
    return 1

def run(out,review,score):
    data=rows(use(review,'samples.jsonl'))
    tables=read(use(score,'stats.json'))
    assert read(use(score,'verified.json'))['raw']==sha(use(review,'samples.jsonl'))
    seen=set()
    groups=defaultdict(lambda:defaultdict(list))
    counts=Counter();examples=[]
    for x in data:
        for v,z in [('draft',x['draft']),*x['results'].items()]:
            counts[v]+=audit(z,x['truth'])
            if not z['parsed']:
                seen.add(z['raw'])
        diff=int(x['results']['M']['correct'])-int(x['results']['P']['correct'])
        groups[x['cluster']][x['q']].append(diff)
        if diff:examples.append(x)
    by_cluster=[np.mean([sum(v)/len(v) for v in each.values()]) for each in groups.values()]
    primary=tables['all']['M-P']
    assert abs(sum(by_cluster)/len(by_cluster)-primary['mean'])<1e-12
    assert len(examples)==primary['win']+primary['lose']
    a=np.array(by_cluster);z=a[a!=0]
    rng=np.random.default_rng(1218)
    p=(int((np.abs((rng.choice([-1,1],size=(50000,len(z)))*z).sum(1))>=abs(z.sum())-1e-10).sum())+1)/50001
    raw=dict(n=len(data),numeric_checks=counts,clusters=len(by_cluster),mean=primary['mean'],
             flip_p=float(p),disagreement_clusters=len(z),unparsed_unique=len(seen),api=0)
    write(out/'verified.json',raw)
    lines(out/'samples.jsonl',examples)
    write(out/'unparsed.json',sorted(seen))
    print(raw)
