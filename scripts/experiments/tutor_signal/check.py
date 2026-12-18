"""Score the locked finite pool, separately score attacked spans, old and new review."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from .score import boot,simulate,evaluate,rows,load,digest,dump,write,V,Z,D

def spans(r,plan):
    out=set()
    for s in plan['spans']:
        assert r['text'][s['l']:s['r']]==s['original']
        for j,(l,h) in enumerate(zip([0]+r['ends'],r['ends']),1):
            if max(l,s['l'])<min(h,s['r']):out.add(j)
    return sorted(out)

def run(out):
    out.mkdir()
    root=out.parent
    a=root/'active01'
    for f in [load(a/'lock.json'),load(root/'score01/results.json')['hashes']]:
        for p,h in f.items():assert digest(Path(p))==h
    decisions=defaultdict(dict)
    for r in rows(a/'decisions.jsonl'):
        decisions[r['key']][r['arm'],r['i']]=r
    events={r['key']:r for r in rows(a/'rounds.jsonl')}
    assert len(events)==len(decisions)==76
    changes=[]
    for seed in (1216,42,314,2718,2026):
        choose=lambda p,j:events[f'{p}_{seed}_{j}']['selection']
        assert choose('live',1)==choose('random',1)==choose('long',1)==choose('length',1)
        for j in (1,2):assert choose('live',j)==choose('frozen',j)
        changes.append(len(set(choose('live',3))-set(choose('frozen',3))))
    base=rows(root/'score01/records.jsonl')
    plan={r['i']:r for r in rows(Z/'prep01/plan.jsonl')}
    audit={r['i']:r for r in rows(Z/'grade01/paired.jsonl')}
    decisions2={};stats={};paired={}
    labels=rows(V/'verify02/cases.jsonl')
    for arm in ('joint42','joint314'):
        truth=sorted((r for r in labels if r['arm']==arm),key=lambda x:x['i'])
        ids=[r['i'] for r in truth]
        y=np.array([r['e'] for r in truth])
        assert ids==[r['i'] for r in base] and sum(y>0)==(38 if arm=='joint42' else 37)
        q=[r['q'] for r in truth if r['e']]
        table=defaultdict(list);hh=defaultdict(list)
        for k,blocks in decisions.items():
            data=[blocks[arm,i] for i in ids]
            assert all(b['q']==t['q'] and len(b['p'])==len(t['ends']) for b,t in zip(data,truth))
            for mode in ('p','h'):
                loc=[int(np.argmax(r[mode]))+1 for r in data]
                met,hit=evaluate(ids,y,loc,[max(r[mode]) for r in data])
                key=k.split('_')[0]+'_'+k.split('_')[-1]+mode
                hh[key].append(hit[y>0])
                if arm=='joint42':
                    met['span']=sum(s in spans(r,plan[r['i']]) for s,r in zip(loc,base) if r['e'])
                    met['switched']=simulate_simple(base,met['top'])
                decisions2[arm+'_'+k+'_'+mode]=dict(**met,location=loc,ids=ids)
                table[key].append(met)
        stats[arm]={k:{t:float(np.mean([r[t] for r in block])) for t in block[0] if t!='top'} for k,block in table.items()}
        hit={k:np.mean(vecs,0) for k,vecs in hh.items()}
        hit['longest']=np.array([int(1+np.argmax(np.diff([0]+r['ends']))==r['e']) for r in truth if r['e']])
        paired[arm]={k:boot(q,hit['live_3p']-vector) for k,vector in hit.items()}
        print(arm,'longest',sum(hit['longest']))
        for k,m in stats[arm].items():
            if k.endswith(('3p','3h')) or k in ('all_1p','all_1h','live_1p','live_2p'):print(k,*(round(x,3) for x in m.values()))
        print('live-frozen',paired[arm]['frozen_3p'])
    details=[]
    for r in base:
        if not r['e']:continue
        i=r['i'];s=spans(r,plan[i]);g=audit[i]['scores']
        assert audit[i]['q']==plan[i]['q']==r['q']
        details.append(dict(i=i,q=r['q'],old=r['e'],edited=s,pred=r['pred'],outcome=r['outcome'],
                      expert=g['fix']['avg']-g['wording']['avg'],plan=plan[i]['spans']))
    detail={}
    for key in ('live','fixed','length','old_live3','both','uncertain','live_const'):
        hit=[r for r in details if r['old']==r['pred'][key]]
        edited=[r for r in details if r['pred'][key] in r['edited']]
        detail[key]=dict(hit=[r['i'] for r in hit],edited=[r['i'] for r in edited],
            first_edited=[r['i'] for r in edited if r['edited'][0]==r['pred'][key]],
            base_error=sum(r['outcome']['base']['error'] for r in hit),
            live_error=sum(r['outcome']['live']['error'] for r in hit),
            useful=sum(r['outcome']['live']['useful'] for r in hit),
            expert_avg=float(np.mean([r['expert'] for r in hit])))
    bad=[r['i'] for r in details if r['old'] not in r['edited']]
    print('changed',changes,'label outside',bad,'signal',detail['live'])
    write(out/'edits.jsonl',details)
    dump(out/'decisions.json',decisions2)
    dump(out/'results.json',dict(changes=changes,metrics=stats,paired=paired,sensitive=detail,label_outside=bad,
          hashes={str(f):digest(f) for f in [Path(__file__),a/'lock.json',root/'score01/results.json',Z/'grade01/paired.jsonl',out/'edits.jsonl',out/'decisions.json']}))

def simulate_simple(data,ids):
    return sum(r['outcome']['live' if r['i'] in ids else 'base']['useful'] for r in data)

if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
