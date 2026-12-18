"""Offline run audit. Write a new receipt, never change grades or predictions."""
import sys
from collections import Counter
from pathlib import Path
from .task import rows, read, write, digest, status, facts, add

def run(o,out):
    out.mkdir()
    p=o/'fit01/result'
    ledger=rows(p/'history.jsonl')
    assert len(ledger)==12 and sum(x['steps'] for x in ledger)==72
    assert all(x['updated']==196 and x['snapshot_equal'] and x['reload'] and x['min_grad']>0 and x['l2']>0 for x in ledger)
    assert read(p/'config.json')['code']==[digest(Path(__file__).with_name(n)) for n in ('runner.py','task.py')]
    steps=[s for f in p.glob('*_steps.jsonl') for s in rows(f)]
    assert len(steps)==66
    for k in [1,2,3]:
        gen=rows(p/f'fixed{k}_source.jsonl')
        assert len(gen)==128
        for j,pair in enumerate(rows(o/f'panel02/learn{k}.jsonl')):
            assert gen[2*j]['id']==pair[0]['id']==gen[2*j+1]['id']==pair[1]['id']
            a,t=[z['content'] for z in gen[j*2:j*2+2]]
            x=status(pair[0],a)['first']
            if x and x==status(pair[1],t)['first'] and x in facts(pair[0])[2]:
                add(out/'same_wrong.jsonl',dict(k=k,idx=j,id=pair[0]['id'],old=x,A=a,T=t))
    assert rows(out/'same_wrong.jsonl')==rows(o/'same_wrong01.jsonl')
    cases=rows(o/'scores01/cases.jsonl')
    grades=rows(o/'content01/paired.jsonl')
    calls=[]
    totals={}
    slots=set()
    for arm in ['start','live','fixed']:
        path=o/'content'/arm/'evaluation'
        assert not read(path/'status.json')['missing']
        scores=rows(path/'scores.jsonl')
        assert len(scores)==len(cases)==len(grades)==140
        by_id={s['id']:s['content_scores'] for s in scores}
        for i,(c,g) in enumerate(zip(cases,grades,strict=True)):
            assert g['id']==c[arm]['id'] and g['qid']==c[arm]['q']
            a=by_id[g['id']]
            dims=['history_score','strategy_score','coherence_score','comprehension_score']
            assert g[arm]['avg']==sum(a[k] for k in dims)/4
        recs=rows(path/'calls.jsonl')
        calls+=recs
        for r in recs:
            assert r['slot'] not in slots
            slots.add(r['slot'])
        totals[arm]=dict(calls=len(recs),n=len(by_id),avg=sum(g[arm]['avg'] for g in grades)/len(grades),
            primary=sum(c[arm]['both'] for c in cases),reused=read(path/'status.json')['reused'])
    assert len(slots)==len(list((o/'attempts').glob('*.json')))<=420
    assert slots==set(range(1,len(slots)+1))
    usage=Counter()
    for t in calls:
        if t.get('usage'):
            for key in ['prompt_tokens','completion_tokens','total_tokens']:usage[key]+=t['usage'][key]
    res=dict(arms=totals,requests=len(calls),usage=usage,without_usage=sum(not t.get('usage') for t in calls),
        measured_updates=len(steps),max_grad_error=max(x['max_grad_diff'] for x in steps),
        same_wrong=len(rows(out/'same_wrong.jsonl')),viewer=digest(o/'从错例看教学评分.html'))
    write(out/'checked.json',res)
    print(res)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
