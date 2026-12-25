"""Describe the effect of label permutation and local repetition with outcomes unmasked."""
from .common import *
def key(t):return t['u'],t['code']
def flips(group,a,b):
    z=[(t[a],t[b]) for t in group]
    out=dict(n=len(z),people=len(set(x['u'] for x,y in z)),meaning_change=sum(x['meaning']!=y['meaning'] for x,y in z),
        symbol_change=sum(x['surface']!=y['surface'] for x,y in z),position_change=sum(x['position']!=y['position'] for x,y in z),
        strong_movement=sum(x['meaning']!=y['meaning'] and not x['near'] and not y['near'] for x,y in z),
        transition=Counter(x['meaning']+y['meaning'] for x,y in z))
    if z and z[0][0]['turn']==3:
        out.update(gained=sum(y['strong'] and not x['strong'] for x,y in z),lost=sum(x['strong'] and not y['strong'] for x,y in z),
          added_refs=sum(x['event']==None and y['event']!=None for x,y in z),
          removed_refs=sum(x['event']!=None and y['event']==None for x,y in z))
    return out
def totals(g):
    y=dict(n=len(g),people=len(set(t['u'] for t in g)),letters=Counter(t['surface'] for t in g),choices=Counter(t['meaning'] for t in g),
           positions=Counter(t['position'] for t in g),near=sum(t['near'] for t in g))
    if g and g[0]['turn']==3:
        y.update(valid=sum(t['event']!=None for t in g),specific_match=sum(t['strong'] for t in g),
             definite_conflict=sum(t['gate']=='conflict' for t in g),gate=Counter(t['gate'] for t in g),
             people_with_ref=len({t['u'] for t in g if t['event']!=None}))
    return y
def combine(g):
    d=defaultdict(dict)
    for t in g:
        k=key(t)
        assert t['variant'] not in d[k]
        d[k][t['variant']]=t
    return list(d.values())
def run(out,audit):
    meta=load(pin(audit,root=NEW));assert meta['extension']=='position' and meta['checked']
    g=rows(pin(audit,'samples.jsonl',NEW))
    repeated=[t for t in g if t['collection']!='fixed' and t['variant']=='original']
    assert len(repeated)==meta['people']*4
    data={k:{} for k in ['own','fixed','help']}
    for c in ('own','fixed'):
        groups=combine([t for t in g if t['collection']==c])
        for name,flag in [('all','all'),('no_card',None),('correct',1),('incorrect',0)]:
            z=[t for t in groups if flag=='all' or t['original']['truth']==flag]
            data[c][name]=dict(arms={k:totals([u[k] for u in z]) for k in ['original','swap','attention','echo']},
                changes={a+'_to_'+b:flips(z,a,b) for a,b in [('attention','echo'),('original','echo'),('original','swap')]})
    table=defaultdict(dict)
    for a in ['own','low','high']:
        z=combine([t for t in g if t['collection']=='help' and t['arm']==a])
        assert len(z)==meta['people']
        data['help'][a]=dict(arms={k:totals([t[k] for t in z]) for k in ['original','swap','order']},
          changes={k:flips(z,'original',k) for k in ['swap','order']})
        for t in z:
            u=t['original']['u'];table[u][a]=t
    data['help']['sensitivity']={v:flips([{k:x[k][v] for k in ['low','high']} for x in table.values()],'low','high')
       for v in ['original','swap','order']}
    dump(out/'samples.jsonl',g)
    write(out/'groups.json',data)
    write(out/'verified.json',dict(audit=audit,split=meta['split'],n=meta['people'],replay=meta['audit'],
           original_vs_primary=Counter(t['prior'][t['turn']]+t['meaning'] for t in repeated),
           checkpoint=sha(pin(meta['gpu'],root=NEW)),api=0,updates=0))
    print('help',data['help']['own']['changes'])
    print('natural',data['own']['all']['changes']['attention_to_echo'])
    print('fixed',data['fixed']['all']['changes']['attention_to_echo'])
