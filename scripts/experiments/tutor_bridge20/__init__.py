"""Pair a change in the probability of an old error with a blinded rewrite."""
from collections import Counter
from pathlib import Path
import re
from ..tutor_loss20 import R, O, rows, read, sha, dump, lines

P = O/'tutor_critic20_20261220_r1/pressure01'
W = O/'tutor_rewrite20_20261220_r1/rewrite01'
PLAN = R/'同稿概率与改对.md'
ARMS=('generic','clue','dk','own','public')
CONTRASTS={'main':('clue','generic',37),'clean':('clue','generic',18),'both':('dk','own',28)}

def cards(source,cases):
    assert len(source)==128 and len(cases)==37
    assert {x['index'] for x in source if x['label']=='wrong'}==set(y['original_i'] for y in cases)
    for i,case in enumerate(cases):
        k=case['original_i']
        datum=source[k]
        assert case['i']==i and datum['index']==k
        assert all(datum[v]==case[v] for v in ['cluster','id','dk','own'])
        assert datum['q']==case['qid'] and datum['seq']==case['old_tokens']
        assert 0<case['cut']<=min(datum['locations'])
        assert all(datum['comment'][v]==case['comments'][v] for v in ['generic','clue'])
    assert sum(z['clean'] for z in cases)==18 and sum(z['own'] and z['dk'] for z in cases)==28

def outcome(d,left,right):
    direction='lower' if d < -1e-6 else 'higher' if d > 1e-6 else 'flat'
    status='both' if left and right else 'first' if left else 'second' if right else 'neither'
    return direction,status

def make(source,cases,records,entries):
    cards(source,cases)
    assert len(records)==128 and len(entries)==185
    by={(x['original_i'],x['arm']):x for x in entries}
    assert len(by)==185
    joined=[]
    for case in cases:
        k=case['original_i']
        r=records[k]
        assert r['index']==k and r['q']==case['qid'] and r['label']=='wrong'
        assert all(r[h]==case[h] for h in ['cluster','id','own','dk'])
        states={}
        for arm in ARMS:
            x=by[k,arm]
            assert x['i']==case['i'] and x['qid']==case['qid']
            assert x['clean']==case['clean'] and x['both']==(case['own'] and case['dk'])
            assert isinstance(x['strict'],bool)
            states[arm]=dict(strict=x['strict'],prob=r['scores'][arm]['p'])
        for key,(left,right,n) in CONTRASTS.items():
            if key=='clean' and not case['clean']:continue
            if key=='both' and not(case['own'] and case['dk']):continue
            u,v=states[left],states[right]
            d=100*(u['prob']-v['prob'])
            kind,status=outcome(d,u['strict'],v['strict'])
            joined.append(dict(group=key,i=k,train_number=k+1,q=r['q'],cluster=r['cluster'],
                               cut=case['cut'],target=source[k]['locations'],first=left,second=right,
                               p1=u['prob'],p2=v['prob'],delta_pp=d,change=kind,result=status))
    return joined

def table(results):
    out={}
    for key,(_,_,n) in CONTRASTS.items():
        data=[x for x in results if x['group']==key]
        assert len(data)==len({x['i'] for x in data})==n
        counts=Counter((x['change'],x['result']) for x in data)
        out[key]={a:{b:counts[a,b] for b in ['first','second','both','neither']} for a in ['lower','higher','flat']}
        assert sum(sum(d.values()) for d in out[key].values())==n
    return out
