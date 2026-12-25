"""Locate losses without refitting the policy or replacing an outcome. Exploratory only."""
from .common import *
from .paired import effect,slot
from .events import bank
from .binding import message_hash
from .explain import measure
import numpy as np,itertools,statistics
def summarize(g):
    if not g:return {'n':0}
    stats={}
    for a in ['original','ask','hint','total','other']:
        z=np.stack([effect(t,'own',a)[:,:,] for t in g])
        v=measure(g,'own',a)
        v['overall_points']=z[:,:,4].sum(axis=0).tolist()
        v['mean_bounds']=z[:,:,4].mean(axis=0).tolist()
        v['strategy_points']=z[:,:,1].sum(axis=0).tolist()
        stats[a]=v
    return dict(n=len(g),q=len(set(t['q'] for t in g)),**stats)
def inspect(peop,jobs,history,refs):
    z=[]
    byslot=defaultdict(list)
    for r in refs:byslot[r['slot']].append(r)
    # The frozen content prompt differs only after the already predicted strategy.
    a,b,c=[rows(C/(name+'.jsonl')) for name in ('dev','dev_ask','dev_hint')]
    for x,t,y,old,ask,hint in zip(peop,jobs,history,a,b,c,strict=True):
        u=x['u'];assert t['u']==u==y['u']
        assert x['id']==old['id']==ask['id']==hint['id']
        assert old['prediction']==ask['prediction']==hint['prediction']==t['prediction']
        messages=[r['public'] for r in [old,ask,hint]]
        assert all(len(v)==2 for v in messages)
        common=[v[1]['content'].split('教学策略：')[0] for v in messages]
        assert all(s==common[0] for s in common)
        strategy=[v[1]['content'].split('教学策略：')[1].splitlines()[0] for v in messages]
        assert len(set(strategy))==1
        now=bank()[t['q']]
        assert bool(now['image'])==t['image']
        d=dict(**t,strategy=strategy[0],common=message_hash(common[0]),stem=now['body'],
            batches=len(x['current']['batches']),history=[dict(**c,body=bank()[c['q']]['body']) for c in x['card']])
        for k in ARMS:
            s=t['slots'][k];doc=y[k];v=byslot[s]
            assert doc['slot']==s and all(r['text']==doc['text'] for r in v)
            d[k]=dict(text=doc['text'],tokens=doc['n_tokens'],ended=doc['terminator'],label=doc['label'],
                        claims=[dict(q=r['q'],scope=r['scope'],claim=r['claim'],record=r.get('visible')) for r in doc['claims']],
                        annotations=[dict(q=r['old'],note=r['note'],code=r['code'],hours=r['lag']/3600 if r['time']=='t' else None) for r in v])
        z.append(d)
    return z
def run(out,paired,history,refs):
    people=frozen();data=inspect(people,rows(pin(paired,'samples.jsonl')),rows(pin(history,'samples.jsonl')),rows(pin(refs,'samples.jsonl')))
    dump(out/'samples.jsonl',data)
    by={};items=defaultdict(list)
    for t in data:items[t['q']].append(t)
    largest=max(items,key=lambda q:len(items[q]))
    for k,g in groups(data).items():by[k]=summarize(g)
    for present in (True,False):
        g=[t for t in data if t['image']==present]
        k='image' if present else 'text'
        by[k]=summarize(g)
        by[k+'_no_largest']=summarize([t for t in g if t['q']!=largest])
        by[k+'_strict']=summarize([t for t in g if t['strict']])
    by['largest']=summarize(items[largest])
    by['no_largest']=summarize([t for t in data if t['q']!=largest])
    for k in ['AH','HH','HA','AA','NH']:
        by[k]=summarize([x for x in data if x['pair']==k])
    for k in ['M','Z','E','U']:
        by['selected_'+k]=summarize([x for x in data if x[assign(x,'own')]['label']['math']==k])
    for k in ['ask','hint']:
        by['selected_'+k]=summarize([x for x in data if assign(x,'own')==k])
    by['both_changed']=summarize([x for x in data if all(assign(x,k)!=assign(x,'own') for k in ('total','other'))])
    by['same_rule']=summarize([x for x in data if all(assign(x,k)==assign(x,'own') for k in ('total','other'))])
    by['original_cut']=summarize([x for x in data if not x['original']['ended']])
    by['original_ended']=summarize([x for x in data if x['original']['ended']])
    leave={}
    for q,g in items.items():
        rest=[t for t in data if t['q']!=q]
        leave[q]=dict(size=len(g),in_group=summarize(g),others=summarize(rest))
    write(out/'groups.json',by);write(out/'drop_one.json',leave)
    see={a:[min(o['others'][a]['mean_bounds'][0] for o in leave.values()),max(o['others'][a]['mean_bounds'][1] for o in leave.values())] for a in ['original','total','other']}
    write(out/'verified.json',dict(api=0,n=len(data),q=len(items),comparison=[paired,history,refs],largest=largest,
          leave_one_out_range=see,strategies=Counter((x['prediction']+' / '+x['strategy']) for x in data)))
    print('drop-one question',see)
    print('overall points',[(k,by[k]['original']['overall_points']) for k in ['largest','image','text','no_largest','same_rule','AH']])
