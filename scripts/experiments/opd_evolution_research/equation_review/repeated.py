"""Identify repeated token prefixes, including BF16 greedy discrepancies across padded batches."""
from .common import *
from .ship import verify
from .stats import delta
from .sensitivity import adjudicate
from collections import Counter,defaultdict

def run(out,check):
    v=read(use(check,'verified.json'))
    _,r,s,d=verify(v['folder'])
    graded={(x['i'],x['stochastic']):x for x in rows(use(check,'samples.jsonl'))}
    raw=rows(r/'samples.jsonl');g=defaultdict(list)
    for x in raw:g[x['i']].append(x)
    diff=[];same=[];first=[];last=[]
    for i,pair in g.items():
        a,b=pair
        assert not a['random'] and b['random']
        if a['draft']!=b['draft']:
            first.extend(graded[i,z] for z in range(2));last.extend(graded[i,z] for z in range(2))
            continue
        first.append(graded[i,0]);last.append(graded[i,1])
        same.append(i)
        for k in s['views']:
            assert a['views'][k]['head']==b['views'][k]['head']
            if a['views'][k]['tokens']==b['views'][k]['tokens']:continue
            w=[max(len(t['views'][k]['head']) for t in raw if t['seed']==z['seed']) for z in (a,b)]
            values=[graded[i,j]['results'][k] for j in (0,1)]
            diff.append(dict(i=i,q=a['q'],view=k,widths=w,raw=[t['raw'] for t in values],
                             primary=[t['correct'] for t in values],
                             reviewed=[adjudicate(a['q'],t['raw'],t['correct']) for t in values]))
    lines(out/'samples.jsonl',diff)
    numbers=dict(exact=len(same),unique=len(first),changes=Counter(x['view'] for x in diff),
           flipped=sum(a['primary'][0]!=a['primary'][1] for a in diff),
           reviewed_flipped=sum(a['reviewed'][0]!=a['reviewed'][1] for a in diff),api=0)
    assert len(first)==len(last)==len(raw)-len(same)
    for label,items in [('first',first),('last',last)]:
        numbers[label]=delta(items,lambda t:t['results']['M']['correct'],lambda t:t['results']['P']['correct'])
        numbers[label+'_draft']=delta(items,lambda t:t['results']['M']['correct'],lambda t:t['draft']['correct'])
    write(out/'verified.json',numbers)
    print(numbers)
