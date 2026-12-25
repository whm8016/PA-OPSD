"""Evaluate only new, exact Content requests after the all-arm offline reconciliation.

This module never queries for training labels. It uses the project's monitored BUPT
transport, the pinned LongTutor Content grader and a single cumulative call ledger.
"""
from . import *
from .plan import DATA,SPECS,verify
from .eval import engine,deck,arrange,CFG,KEYS,replay,lookup
from ..dk_teacher128.compare import ledger
from ..main24.baseline import METRICS
from .stats import paired
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import statistics,collections,sys
from statistics import mean
C=R/'content'
CALLS=C/'calls'

def validate(d):
    hidden();verify()
    z=read(d/'verified.json')
    assert z['plan']==sha(R/'plan.json') and z['api']==0 and z['config']==CFG
    assert z['n']==1120 and len(z['runners'])==len(SPECS)==8
    assert all(sha(d/k)==v for k,v in z['manifest'].items())
    assert deck.UPSTREAM=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    assert deck.MODEL=='deepseek-v4-flash' and deck.GATEWAY=='https://myai.bupt.edu.cn/llm-gw/v1'
    cross=read(R/'full_check01/verified.json')
    assert set(cross['runs'].values())==set(z['runners']) and cross['mode']=='full' and cross['matched']==128
    sc,refs=deck.source()
    by={k:rows(d/(k+'.jsonl')) for k in SPECS}
    for name in z['runners']:
        arm=name.split('_')[0];job=R/name
        assert sha(job/'verified.json')==cross['artifacts'][arm]
        assert sha(job/'result/responses.jsonl')==read(job/'verified.json')['artifacts']['responses.jsonl']
        view=d/('bound_'+arm) if (d/('bound_'+arm)).is_dir() else job
        assert sha(view/'result/responses.jsonl')==sha(job/'result/responses.jsonl')
        assert engine.bind(arm,sc,refs,job=view,directory=d,loader=lambda:(None,rows(DATA/'dev.jsonl')))==by[arm]
    requests,dup=arrange(by,lookup(sc,refs,by))
    assert requests==rows(d/'requests.jsonl') and dup==read(d/'reuse.json')
    live=[x for x in requests if x['key']]
    assert len({x['key'] for x in live})==z['needed']==len(live)
    assert len(dup)+len(requests)==1120 and all(sha(v['source'])==v['sha'] for v in dup.values() if 'source' in v)
    return sc,refs,by,requests,dup

def authorize(d):
    proof=read(R/'content_budget.json')
    assert proof['dry']==sha(d/'verified.json') and proof['plan']==sha(R/'plan.json')
    assert proof['needed']==read(d/'verified.json')['needed']
    from .prior import SECOND,previous,PROOF
    if R==SECOND:
        assert proof['prior_receipt']==PROOF and previous()[0]['calls']==proof['prior_task_calls']
        assert 0<=proof['planned']<=proof['needed'] and proof['limit']==proof['planned']+proof['retries']
        assert sha(R/proof['freeze']/'requested.jsonl')==proof['selected']
        assert sha(S/'budget.py')==proof['source'] and proof['ceiling']==1000
    else:
        assert proof['prior_task_calls']>=0 and proof['limit']==proof['needed']+proof['retries']
    assert proof['prior_task_calls']+proof['limit']<=proof['ceiling']
    assert proof['ceiling']<=1000 or proof['specific_consent']
    assert proof['needed']>=0 and proof['retries']>=0
    inv=R/proof['inventory']/'verified.json'
    assert inv.parent.parent==R and sha(inv)==proof['inventory_proof']
    extra=read(inv)
    assert extra['dry']==proof['dry'] and extra['api']==0 and extra['needed']==proof['needed']
    assert extra['n']==1120 and extra['potential_matches']==0
    assert extra['file_check']==sha(inv.parent/'scan.json') and not read(inv.parent/'scan.json')['overlaps']
    assert not (C/'paused.json').exists()
    return proof

class CheckedPool(ThreadPoolExecutor):
    """Smaller transport concurrency, no retries beyond ledger. Stop on widespread failure."""
    def __init__(self,*args,**kw):
        super().__init__(max_workers=3)
    def map(self,fn,work,*args,**kw):
        seq=list(work)
        for start in range(0,len(seq),6):
            todo=seq[start:start+6]
            yield from super().map(fn,todo,*args,**kw)
            failures=sum(engine.last(x,CALLS).get('scores') is None for x in todo)
            if (len(todo)>=4 and failures>=3) or any(read(p).get('status') in (401,403) for p in CALLS.glob('*.error')):
                raise RuntimeError('Transport pause. Inspect the latest ledger and HTTP statuses before resuming.')

def online(tag,dry):
    """Manually started only. No hard-coded new budget or independent per-arm resets."""
    hidden()
    from .prior import SECOND
    if R!=SECOND or (R/'grade02/pause_after_completed_batch.json').exists():
        raise RuntimeError('This ledger is closed. No new Content requests.')
    from .budget import verify_pick
    d=R/dry;b=authorize(d);sc,refs,by,requests,dup=validate(d)
    assert sha(R/'content_budget.json')==read(R/b['freeze']/'verified.json')['proof']
    requests=verify_pick(d,by,requests,b)
    out=R/tag;out.mkdir()
    C.mkdir(exist_ok=True)
    claimed,repeated=engine.budget(CALLS)
    assert claimed<=b['limit'] and repeated<=b['retries']
    index={x['slot']:x for x in requests}
    for p in CALLS.glob('*.claim'):
        k=read(p)
        assert k['slot'] in index and k['key']==index[k['slot']]['key'] and k['model']==deck.MODEL
    for j in requests:
        if engine.last(j,CALLS).get('scores') is not None:
            assert replay(sc,j,CALLS)
    dump(out/'before.json',dict(dry=dry,budget=sha(R/'content_budget.json'),source=sha(__file__),
        transport=sha(engine.__file__),previous=ledger(CALLS),count=len(requests)))
    def batches(sc2,ref2):
        assert refs==ref2 and sc2 is sc
        yield 'all',requests
    try:
        if requests:
            with patch.object(engine,'ThreadPoolExecutor',CheckedPool):
                engine.execute(C,b['limit'],b['retries'],batches)
    except BaseException:
        dump(out/'interrupted.json',ledger(CALLS))
        raise
    finally:
        print('actual',ledger(CALLS),flush=True)
    dump(out/'after.json',ledger(CALLS))

def finish(tag,dry):
    d=R/dry;sc,refs,by,requests,dup=validate(d)
    dest=R/tag;dest.mkdir()
    paid={j['slot']:replay(sc,j,CALLS) for j in requests}
    budget=authorize(d)
    board={};summary={};contrasts={};split=rows(R/'audit02/dev_overlap.jsonl')
    for name,js in by.items():
        result=[]
        for j,s in zip(js,split,strict=True):
            assert j['id']==s['id']
            item=dup.get(j['slot'])
            if not item:origin='new';rec=paid[j['slot']]
            elif 'repeat' in item:origin='repeat';rec=paid[item['repeat']]
            else:origin='archive';rec=item
            if rec:
                assert sha(rec['source'])==rec['sha']
                values=rec['scores']
                assert set(values)==set(KEYS) and all(1<=v<=5 for v in values.values())
                score=mean(values[k] for k in METRICS)
            else:values=score=None
            result.append(dict(id=j['id'],q=s['q'],slot=j['slot'],key=j['key'],source=origin,record=rec,
                 scores=values,mean4=score,strict=s['strict']))
        lines(dest/(name+'.jsonl'),result)
        board[name]=result
        summary[name]={}
        for key in ['all','strict']:
            vs=[x for x in result if key=='all' or x['strict']]
            n=len(vs);ok=sum(x['scores'] is not None for x in vs)
            summary[name][key]=dict(n=n,ok=ok,missing=[x['slot'] for x in vs if x['scores'] is None],
                source=dict(collections.Counter(x['source'] for x in vs)),mean4=mean(x['mean4'] for x in vs) if ok==n else None,
                dimensions={k:mean(x['scores'][k] for x in vs) for k in sorted(KEYS)} if ok==n else {})
    for key in ['all','strict']:
        contrast={}
        for pair in verify()['paired']+['b6-b5','b1-b0','b2-b0','b3-b0','b4-b0','b5-b0','b6-b1']:
            a,b=pair.split('-')
            if any(summary[k][key]['missing'] for k in (a,b)):continue
            mat=[[x for x in board[k] if key=='all' or x['strict']] for k in [a,b]]
            assert [x['id'] for x in mat[0]]==[x['id'] for x in mat[1]]
            qs=[x['q'] for x in mat[0]]
            contrast[pair]={field:paired(qs,*[[x['mean4'] if field=='mean4' else x['scores'][field] for x in group] for group in mat]) for field in ['mean4',*sorted(KEYS)]}
        contrasts[key]=contrast
    dump(dest/'summary.json',summary);dump(dest/'contrasts.json',contrasts)
    balance=ledger(CALLS)
    dump(dest/'verified.json',dict(inputs=sha(d/'verified.json'),balance=balance,budget=sha(R/'content_budget.json'),
        cfg=CFG,complete=all(not v['all']['missing'] for v in summary.values()),
        requested_arms=budget.get('arms',list(SPECS)),
        requested_complete=all(not summary[k]['all']['missing'] for k in budget.get('arms',list(SPECS))),
        files={p.name:sha(p) for p in dest.iterdir()}))
    print('ledger',balance,'scores',[(k,v['all']['ok'],v['all']['mean4']) for k,v in summary.items()])
