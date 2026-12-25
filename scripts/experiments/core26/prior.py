"""Read-only, bound Content cache from the previous trial and exact four-axis evaluations."""
from . import R,rows,read,sha
from ..opd_evolution_research import content_deck as deck
from ..tutor_loss20.grade import CFG

FIRST=R.parent/'core26_20261221_r1'
SECOND=R.parent/'core26_20261221_r2'
PROOF='66643f519eb22f468ee824b9d880a889f3aaf40c73cb9ad37a382924b6fb852e'

def previous():
    assert R==SECOND
    d=FIRST/'account01'
    assert sha(d/'verified.json')==PROOF
    a=read(d/'verified.json')
    assert a['plan']==sha(FIRST/'plan.json')==read(R/'plan.json')['definition']['prior']
    assert a['dry']==sha(FIRST/'dry06/verified.json') and sha(FIRST/'content_budget.json')==a['budget']
    assert a['endpoint']==deck.GATEWAY and a['judge']==deck.MODEL and a['upstream']==deck.UPSTREAM
    assert not any(a[k] for k in ('demo','correction','diagnosis','duplicate_successes'))
    assert a['attempts']==sha(d/'attempts.jsonl')
    it=rows(d/'attempts.jsonl')
    reason=read(FIRST/'grade02/pause_after_completed_batch.json')
    c=FIRST/'content/calls'
    assert len(it)==a['calls']==len(list(c.glob('*.claim')))==reason['claimed']==326
    assert not reason['outstanding'] and reason['budget']==a['budget']
    assert all(read(c.parent/'config.json')[k]==v for k,v in CFG.items())
    ok=set()
    for i,x in enumerate(it,1):
        assert x['seq']==i and x['key'] not in ok
        p=c/(x['slot']+'.%02d.claim'%(x['attempt']-1))
        assert sha(p)==x['claim'] and read(p)['key']==x['key']
        assert sha(p.with_suffix('.score'))==x['score'] and bool(read(p.with_suffix('.score'))['scores'])==x['ok']
        if x['ok']:ok.add(x['key'])
    assert len(ok)==a['successful_unique']==321
    return a,ok

def candidates(sc,refs,db):
    if R!=SECOND:return
    receipt,ok=previous()
    gold={r['_key']:sc._norm_text(r['content']) for r in refs}
    def add(job,cfg):
        assert job['gold']==gold[job['id']] and deck.bind(sc,job['pred'],job['gold'])==job['key']
        db[job['id'],job['key']].append((cfg,job))
    fn=FIRST/'dry06/requests.jsonl'
    assert sha(fn)==read(fn.parent/'verified.json')['manifest'][fn.name]
    used=set()
    for j in rows(fn):
        if j['key'] in ok:
            assert j['key'] not in used
            used.add(j['key'])
            add(j,FIRST/'content/config.json')
    assert used==ok
    # These runs have two evaluation modes. Never include the IC scores.
    for cfg in sorted(R.parent.glob('*/grades/*/official/config.json')):
        if any(read(cfg).get(k)!=v for k,v in CFG.items()):continue
        meta=read(cfg.parents[2]/'config.json')
        if not (meta.get('model')==deck.MODEL and meta.get('endpoint')==deck.GATEWAY
                and meta.get('thinking')=='disabled' and meta.get('official_max_tokens')==2500):continue
        other=cfg.parent.parent/'official.jsonl'
        if not other.is_file():continue
        for j in rows(other):
            if j['id'] in gold and j['gold']==gold[j['id']] and j['key']:
                add(j,cfg)

    # Standalone equal-weight runs use scoreNN/jobs.jsonl, not content/.
    for cfg in sorted(R.parent.glob('*/score[0-9][0-9]/config.json')):
        jobs=cfg.parent/'jobs.jsonl'
        if not jobs.is_file() or any(read(cfg).get(k)!=v for k,v in CFG.items()):continue
        if not (cfg.parent/'calls').is_dir():continue
        items=rows(jobs)
        if not items or not {'id','pred','gold','slot','key'}<=set(items[0]):continue
        assert len(items)==len(gold)==len({j['id'] for j in items})==140
        assert set(gold)=={j['id'] for j in items}
        for j in items:
            if j['key']:add(j,cfg)
