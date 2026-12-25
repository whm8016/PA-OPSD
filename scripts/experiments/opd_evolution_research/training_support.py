"""What evidence could distinguish two real learners on one target? No synthetic student or new labels."""
from collections import defaultdict,Counter
from itertools import combinations
from .common import *
from .deploy import audited
from .bank import contexts
from .release_join import opened,parse_visible,SEAL
from .support import opposite
MATCHES=('full_path','operation','same_condition_role','strict_transfer')
def clean(v):
    d=defaultdict(set)
    for ev in v:d[ev['q']].add(ev['correct'])
    return {k:sorted(x) for k,x in d.items()}
def polarity(v):
    x={e for y in v.values() for e in y}
    return 'all_wrong' if x=={0} else 'all_right' if x=={1} else 'mixed' if x else 'none'
def pairs(a,b,types):
    assert a['q']==b['q'] and a['u']!=b['u']
    d={}
    for k in types:
        x,y=a[k],b[k]
        pure={polarity(x),polarity(y)}=={'all_wrong','all_right'}
        d[k]=dict(both=bool(x and y),pure=pure,opposite=opposite(x,y))
    return dict(q=a['q'],left=a['u'],right=b['u'],front=a['diag']==b['diag'] and a['strategy']==b['strategy'],
                text=not a['image'] and not b['image'],channels=d)
def summary(a,types):
    records=[pairs(x,y,types) for x,y in combinations(a,2) if x['q']==y['q']]
    def report(v):
        return dict(pairs=len(v),q=len({r['q'] for r in v}),learners=len({i for r in v for i in [r['left'],r['right']]}))
    result=dict(n=len(a),q=len({x['q'] for x in a}),text=sum(not x['image'] for x in a),coded=sum(x['coded'] for x in a),pairs=report(records))
    modes=dict(all=records,text=[r for r in records if r['text']],front=[r for r in records if r['front']],text_front=[r for r in records if r['text'] and r['front']])
    result['channels']={}
    for k in types:
        result['channels'][k]=dict(marginal=dict(Counter(polarity(x[k]) for x in a)),people=sum(bool(x[k]) for x in a),
               subjects=len({x['q'] for x in a if x[k]}),matched={mode:{kk:report([r for r in vs if r['channels'][k][kk]]) for kk in ('both','pure','opposite')} for mode,vs in modes.items()})
    return records,result
def run(out,release):
    meta=read(use(release,'info.json'));assert meta['seal']==SEAL
    roles={r['u']:r for r in rows(use(release,'samples.jsonl')) if r['role'] in ('fit','validation')}
    assert len(roles)==54
    people=rows(audited('people.jsonl'));all0=rows(audited('events.jsonl'));ys=rows(audited('outcomes_A.jsonl'))
    lib,db=opened()
    _,old,check=contexts()
    assert len(old)==420
    outrows=[];types=['cards']+[k+'_'+p for k in MATCHES for p in ('full','shown')]
    for v in sorted(old,key=lambda r:r['u']):
        u=v['u'];p=people[u-1];t=p['t'];q=p['q'];sid=p['sample_id']
        assert (u,q,sid)==(p['u'],v['q'],v['id']) and 1<=u<=420
        history=[]
        for j in range((u-1)*199,u*199):
            e,y=all0[j],ys[j]
            assert e['u']==u and e['i']==y['i']==j and e['t']==y['reveal']
            history.append(dict(sample_id=sid,i=j,pos=e['pos'],q=e['q'],t=e['t'],correct=1-y['miss'] if e['t']<t else None))
        z=db.replay(sid,q,t,history,task=lib.TASK,version=lib.VERSION)
        ev=z['evidence'];pool={x['i']:x for x in ev}
        assert all(x['t']<t for x in ev) and z['prefix_size']==sum(e['t']<t for e in history)
        text=v['public'][1]['content']
        q0,t0,shown=parse_visible(text,ev)
        assert (q0,t0)==(q,t) and shown=={i for x in v['history'] for i in x['events']}
        assert v['prompt']==prompt(v['public'])
        case=roles.get(u)
        if case:assert sorted(shown)==case['card_ids'] and case['id']==sid and case['q']==q
        item=db.get_item(q)
        a=dict(u=u,q=q,role=case['role'] if case else 'other',diag=v['prediction'],coded=bool(item['math']),
               strategy=text.split('\n教学策略：')[1].splitlines()[0],image='-image_' in text.split('\n学情记录\n')[0],
               cards=clean([pool[i] for i in shown]))
        for k in MATCHES:
            h=z['channels'][k];all_ids=set(h['support_i']+h['counter_i'])
            assert all_ids=={e['i'] for e in ev if k in e['relations']}
            assert all(pool[i]['first'] and pool[i]['cluster']!=item['cluster'] for i in all_ids)
            if case:
                hh=case['channels'][k]
                assert sorted(all_ids)==hh['events'] and sorted(all_ids&shown)==hh['visible']
            a[k+'_full']=clean([pool[i] for i in all_ids])
            a[k+'_shown']=clean([pool[i] for i in all_ids&shown])
        outrows.append(a)
    assert [x['u'] for x in outrows]==list(range(1,421))
    fit=[r for r in outrows if r['role']=='fit']
    assert len(fit)==len({x['q'] for x in fit})==32
    pair,stats=summary(outrows,types)
    _,summary_fit=summary(fit,types)
    lines(out/'samples.jsonl',outrows);lines(out/'pairs.jsonl',pair)
    write(out/'report.json',dict(pool=stats,fit=summary_fit))
    write(out/'info.json',dict(source=check,release=release,math=SEAL,api=0,steps=0,
       scope='Archived public prompts before new training. Natural overlap, not a new split or a pedagogical label.'))
    print(stats['pairs'],summary_fit['pairs'])
    for k,x in stats['channels'].items():
        print(k,x['people'],x['subjects'],[r['pairs'] for r in x['matched']['all'].values()],
              [r['pairs'] for r in x['matched']['text_front'].values()])
