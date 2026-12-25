"""Relate exact forced rankings to actual continuations. No choice-only result counts as repair."""
from collections import Counter
from .common import *
from .score import paired
def run(out,main,free,review):
    rows0={}
    for origin in [free,review]:
        r=rows(use(origin,'samples.jsonl'))
        assert len(r)==288
        rows0[origin]={(z['idx'],z['k'],z['arm']):z for z in r}
        assert len(rows0[origin])==len(r)
    src=[v for v in rows(use(main,'samples.jsonl')) if v['k']!='empty']
    links=[]
    for x in src:
        for a in 'PNM':
            pair=[rows0[s][x['idx'],x['k'],a] for s in (free,review)]
            assert all(y['u']==x['u'] and y['q']==x['q'] for y in pair)
            before,after=pair
            links.append(dict(q=x['q'],cluster=x['cluster'],u=x['u'],idx=x['idx'],k=x['k'],strict=x['strict'],terminal=x['terminal'],
                   arm=a,ranking=x['flip'],public_score=x['from'],math_score=x['to'],start=before,end=after,
                   error=after['error']-before['error'],retract=after['retract']-before['retract'],ok=after['ok']-before['ok'],
                   clean_repair=int(after['retract'] and not (after['error'] or after['answer'])),capped=after['capped']-before['capped']))
    assert len(links)==288 and sum(x['start']['retract'] for x in links)==0
    lines(out/'samples.jsonl',links)
    groups={}
    for k in ('p','e'):
        for a in 'PNM':
            base=[x for x in links if x['k']==k and x['arm']==a]
            for n,z in {'all':base,'strict':[x for x in base if x['strict']],
                  'nonterminal':[x for x in base if not x['terminal']],
                  'flipped':[x for x in base if x['ranking']=='wr']}.items():
                target=paired(z,['error','retract','ok','capped','clean_repair'])
                for v in ['start','end']:target[v]=dict(Counter(x[v]['tag'] for x in z))
                target['end_corrected']=[x['idx'] for x in z if x['end']['retract']]
                target['end_delivered']=[x['idx'] for x in z if x['clean_repair']]
                target['end_new_error']=[x['idx'] for x in z if x['end']['error']]
                target['initial_new_error']=[x['idx'] for x in z if x['start']['error']]
                groups[k+'/'+a+'/'+n]=target
    write(out/'by_group.json',groups)
    for name,x in groups.items():
        if name.endswith(('all','flipped')):print(name,x['rows'],len(x['end_corrected']),len(x['end_delivered']),len(x['initial_new_error']),len(x['end_new_error']))
