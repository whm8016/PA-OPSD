"""Paired score decomposition for a question with two symbol assignments. Does not select drafts."""
from .common import *
from statistics import fmean,median
PLAN=NEW/'动作对照的概率补充.md'

def semantic(x):
    assert len(x['semantic'])==len(x['lexical'])==len(x['logp'])
    assert set(x['semantic'])==set(x['lexical'])==set(x['logp'])
    p={a:x['logp'][b] for a,b in zip(x['semantic'],x['lexical'],strict=True)}
    assert p[x['meaning']]==max(p.values())
    return p

def align(a,b):
    assert a['variant']=='original' and b['variant']=='swap'
    assert all(a[k]==b[k] for k in ('u','q','arm','previous','collection','truth','turn','order','code','prior','semantic'))
    x,y=semantic(a),semantic(b)
    positive,negative='HA' if a['turn']==0 else 'PR'
    assert a['lexical']==a['semantic']
    assert a['lexical'][1::-1]+a['lexical'][2:]==b['lexical']
    one=x[positive]-x[negative];two=y[positive]-y[negative]
    avg=(one+two)/2;shift=(one-two)/2
    remaining={k:(x[k]+y[k])/2 for k in a['semantic']}
    assert abs(avg-remaining[positive]+remaining[negative])<1e-5
    # Quantized logits have differences at least 1/16 in these prefixes. Remove log_softmax rounding dust only.
    top=''.join(k for k,v in remaining.items() if max(remaining.values())-v<1e-5)
    identifiers={k:a[k] for k in ('u','q','arm','collection','truth','turn','code')}
    return dict(**identifiers,first=one,second=two,residual=avg,shift=shift,
        surface=[a['surface'],b['surface']],choices=[a['meaning'],b['meaning']],
        stable=a['meaning']==b['meaning'],tied=abs(avg)<1e-5,tight=abs(avg)<=.25001,
        competing=top,mean_logp=remaining,original_mass=a['mass'],alternate_mass=b['mass'])

def summarize(g):
    if not g:return dict(n=0)
    v=[x['residual'] for x in g];w=[x['shift'] for x in g]
    return dict(n=len(g),users=len({x['u'] for x in g}),stable=sum(x['stable'] for x in g),
        first=fmean(x['first'] for x in g),second=fmean(x['second'] for x in g),
        residual=fmean(v),median=median(v),shift=fmean(w),abs_shift=fmean(map(abs,w)),
        abs_residual=fmean(map(abs,v)),higher=sum(z>1e-5 for z in v),lower=sum(z< -1e-5 for z in v),
        ties=sum(x['tied'] for x in g),tight=sum(x['tight'] for x in g),competing=Counter(x['competing'] for x in g))

def paired(pairs):
    if not pairs:return dict(n=0)
    d=[x['residual']-y['residual'] for x,y in pairs]
    return dict(n=len(d),mean=fmean(d),median=median(d),higher=sum(v>1e-5 for v in d),lower=sum(v< -1e-5 for v in d),
        tight=sum(abs(v)<=.25001 for v in d),rank_change=sum(x['competing']!=y['competing'] for x,y in pairs),
        initial_strict_flip=sum(x['residual']*y['residual']<0 and min(abs(t['residual']) for t in [x,y])>1e-5 for x,y in pairs))
def run(out,stage):
    src=load(pin(stage,root=NEW));raw=rows(pin(stage,'samples.jsonl',NEW))
    groups=defaultdict(dict)
    for x in raw:
        k=x['u'],x['collection'],x['arm'],x['code']
        assert x['variant'] not in groups[k]
        groups[k][x['variant']]=x
    rec=[align(t['original'],t['swap']) for t in groups.values()]
    dump(out/'samples.jsonl',rec)
    help_by={k:{t['u']:t for t in rec if t['collection']=='help' and t['arm']==k} for k in ['own','low','high']}
    assert all(len(z)==src['n'] for z in help_by.values())
    stats={'help':{k:summarize(list(g.values())) for k,g in help_by.items()}}
    stats['high_minus_low']=paired([(t,help_by['low'][u]) for u,t in help_by['high'].items()])
    for category in ('own','fixed'):
        g=[t for t in rec if t['collection']==category]
        stats[category]={k:summarize([t for t in g if t['truth']==label]) for k,label in
                         [('right',1),('wrong',0),('none',None)]}
        both=[]
        for u in {x['u'] for x in g}:
            person=[v for v in g if v['u']==u]
            if len(person)==2 and {x['truth'] for x in person}=={0,1}:
                both.append(sorted(person,key=lambda x:x['truth'],reverse=True))
        stats[category]['right_minus_wrong']=paired(both)
    write(out/'groups.json',stats)
    write(out/'verified.json',dict(n=len(rec),source=stage,split=src['split'],plan=sha(PLAN),updates=0,api=0))
    print(stats['help']['own'],stats['high_minus_low'],stats['fixed']['right_minus_wrong'])
