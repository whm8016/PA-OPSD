"""Reconcile each 140-person comparison with its exact saved request and attempts."""
from . import R,read,rows,dump,lines,sha
from .plan import verify,SPECS
from .grading import authorize,ledger,CALLS,deck
from collections import Counter,defaultdict
from pathlib import Path
import sys

def audit(tag,dry,score):
    plan=verify();request=R/dry;out=R/score
    b=authorize(request);d=read(request/'verified.json')
    proof=read(out/'verified.json')
    assert proof['inputs']==sha(request/'verified.json') and proof['balance']==ledger(CALLS)
    assert all(sha(out/k)==s for k,s in proof['files'].items())
    archive=read(request/'reuse.json')
    saved=rows(request/'requests.jsonl')
    first={x['slot']:x for x in saved}
    assert len(first)==len(saved) and len(first)+len(archive)==1120
    history=defaultdict(list);claims=[];normal=Counter()
    raw_use=Counter();fees=Counter()
    for f in sorted(CALLS.glob('*.claim'),key=lambda f:read(f)['seq']):
        c=read(f)
        assert c['model']==deck.MODEL and c['seq']==len(claims)+1
        slot=c['slot']
        assert slot in first and slot not in archive
        x=first[slot];assert x['key']==c['key']
        inv=history[slot]
        assert not any(a['ok'] for a in inv),'a successful call was repeated'
        assert f.stem==slot+f'.{len(inv):02d}'
        sp=f.with_suffix('.score')
        s=read(sp) if sp.exists() else None
        ok=bool(s and s['scores'] is not None)
        if s:assert s['key']==x['key'] and s['slot']==slot
        diag='unconfirmed';usage=None
        if f.with_suffix('.json').exists():
            rep=read(f.with_suffix('.json'))
            assert rep['model']==c['model']
            usage=rep['usage']
            assert usage['prompt_tokens']+usage['completion_tokens']==usage['total_tokens']
            raw_use.update({k:usage[k] for k in ('prompt_tokens','completion_tokens','total_tokens')})
            for k in ('cost','cost_cny','total_cost','amount','fee'):
                if usage.get(k) is not None:fees[k]+=float(usage[k])
            diag=rep['choices'][0]['finish_reason']
        elif f.with_suffix('.error').exists():
            diag='error '+str(read(f.with_suffix('.error'))['status'])
        else:assert not ok
        normal[diag]+=1
        row=dict(seq=c['seq'],slot=slot,key=x['key'],attempt=len(inv)+1,ok=ok,termination=diag,
            claim=sha(f),score=sha(sp) if sp.exists() else None,usage=None if not usage else usage['total_tokens'])
        inv.append(row);claims.append(row)
    valid={k for k,v in history.items() if v[-1]['ok']}
    assert len(claims)<=b['limit'] and len(claims)-len(history)<=b['retries']
    assert dict(raw_use)==proof['balance']['usage']
    assert len({first[s]['key'] for s in history})==len(history)
    achieved=Counter()
    byarm={};scores={}
    for k in SPECS:
        reports=rows(out/f'{k}.jsonl');jobs=rows(request/f'{k}.jsonl')
        assert len(reports)==len(jobs)==140
        stat=Counter()
        for r,j in zip(reports,jobs,strict=True):
            slot=r['slot']
            assert j['slot']==slot and j['id']==r['id'] and j['key']==r['key']
            kind=r['source'];stat[kind]+=1;achieved[kind]+=1
            if not r['scores']:stat['missing']+=1;achieved['missing']+=1
            if kind=='new':
                assert first[slot]==j
                if j['key']:assert bool(r['scores'])==(slot in valid)
            elif kind=='repeat':
                p=archive[slot]['repeat']
                assert p in first and all(first[p][n]==j[n] for n in ['id','key','gold','pred'])
            else:assert archive[slot]['scores']==r['scores']
            if r['scores']:assert sha(r['record']['source'])==r['record']['sha']
            scores[slot]=r['scores']
        byarm[k]=dict(stat)
    for slot,v in archive.items():
        if 'repeat' in v:assert scores[slot]==scores[v['repeat']]
    assert achieved['archive']==d['matched'] and achieved['repeat']==d['duplicates'] and achieved['new']==d['needed']+d['blank']
    f=R/tag;f.mkdir()
    lines(f/'attempts.jsonl',claims)
    report=dict(endpoint=deck.GATEWAY,judge=deck.MODEL,upstream=deck.UPSTREAM,plan=sha(R/'plan.json'),
        dry=sha(request/'verified.json'),budget=sha(R/'content_budget.json'),scoring=sha(out/'verified.json'),
        slots=sum(len(rows(out/f'{k}.jsonl')) for k in SPECS),by_arm=byarm,reconciled=dict(achieved),new_unique=len(history),
        calls=len(claims),retries=len(claims)-len(history),unused=b['limit']-len(claims),
        successful_unique=len(valid),duplicate_successes=0,missing_requests=d['needed']-len(valid),
        reasons=dict(normal),usage=dict(raw_use),fee_fields=dict(fees),demo=0,correction=0,diagnosis=0,
        attempts=sha(f/'attempts.jsonl'),script=sha(__file__))
    from .prior import SECOND,previous
    if R==SECOND:
        from .budget import verify_pick
        prev,ok=previous()
        allowed=verify_pick(request,{k:rows(request/(k+'.jsonl')) for k in SPECS},saved,b)
        assert set(history)<={x['slot'] for x in allowed}
        assert not {x['key'] for x in claims}&ok and prev['calls']+len(claims)<=b['ceiling']
        report.update(previous=prev['calls'],cumulative_calls=prev['calls']+len(claims),
             prior_overlap=0,prior_proof=b['prior_receipt'],prior_usage=prev['usage'],
             cumulative_tokens=prev['usage']['total_tokens']+raw_use['total_tokens'],
             planned=b['planned'],deferred=b['secondary_deferred'],scheduled_arms=b['arms'],
             requests_outstanding=b['planned']-len(valid),scheduled_complete=proof['requested_complete'])
    dump(f/'verified.json',report)
    print(report)
if __name__=='__main__':audit(*sys.argv[1:])
