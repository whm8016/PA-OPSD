"""Independent CPU checks on each recovered prediction, probe and training trace."""
from . import *
from .execute import cohort,sources
import copy,math
def score(z,ids):
    assert len(z['score'])==len(ids)
    assert all(v<=.00001 and math.isfinite(v) for v in z['score'])
    assert abs(sum(z['score'])-z['total'])<.002 and abs(z['total']/len(ids)-z['avg'])<.0001
def probe(x,y):
    for key in ('id','i','q','kind'):assert x[key]==y[key]
    assert y['prompt']==prompt(x['public'])+x['pre']
    assert set(y['variants'])==set('ABCDEF' if x['bad'] else 'A')
    good,bad=x['good'],x['bad']
    if bad:
        j=next(i for i,(a,b) in enumerate(zip(good,bad)) if a!=b)
        assert y['split']==j and y['pair']==[good[j],bad[j]]
    else:assert y['split'] is None
    score(y['student']['g'],good)
    if bad:score(y['student']['b'],bad)
    for c,v in y['variants'].items():
        t=copy.deepcopy(x['teacher']);t[-1]['content']+=x['variants'][c]
        assert prompt(t)+x['pre']==v['prompt'] and v['q']==y['variants']['A']['q']
        score(v['g'],good)
        if bad:score(v['b'],bad)
        assert v['err']<2e-6 and v['div']>=-3e-5 and v['norm']>=0
        assert abs(v['dq'][1]-v['dq'][0]-v['favor'])<1e-6
        for i in (0,1):assert abs(math.exp(v['q'][i])-math.exp(v['p'][i])-v['dq'][i])<.000006

def check(job,c):
    arm=c['arm'];short=c['short'];dest=job/'result';expected=cohort(arm,short)
    m=read(dest/'done.json');initial=read(dest/'initial.json')
    assert m['parent']==BASE==initial['teacher'] and m['seed']==42 and m['deterministic']
    assert m['arm']==arm and m['short']==short and m['params']==392 and m['api']==0
    assert initial['weights_sha256']==m['initial']['weights_sha256'] and initial['numel']==20185088
    train='fit' in expected
    assert m['steps']==((1 if short else 32) if train else 0) and (m['initial']!=m['final'])==train
    a=dict(plan=c['plan'],arm=arm,short=short,sources=sources(arm),steps=m['steps'],seconds=m['seconds'],
           init=initial['weights_sha256'],final=m['final']['weights_sha256'],api=0,
           artifacts={str(p.relative_to(dest)).replace(chr(92),'/'):sha(p) for p in sorted(dest.rglob('*')) if p.is_file()})
    if arm=='p0':
        scores=rows(dest/'scores.jsonl')
        for x,y in zip(expected['p0'],scores,strict=True):probe(x,y)
        a.update(n=len(scores),active=sum(x['split'] is not None for x in scores),dev=0,fit=0)
        assert a['active']==(3 if short else 29)
    else:
        replies=rows(dest/'responses.jsonl')
        for x,y in zip(expected['dev'],replies,strict=True):
            assert x['id']==y['id'] and x['prediction']==y['prediction']
            assert prompt(x['public'])==y['prompt'] and y['raw']==(arm=='raw')
            seq=y['tokens'];assert 0<len(seq)<=320 and not set(seq[:-1]).intersection(initial['stops'])
            assert (seq[-1] in initial['stops'])==y['stop'] and (y['stop'] or len(seq)==320)
            assert engine().decode(seq,skip_special_tokens=True)==y['content']
        from ..opd_evolution_research.content_deck import ARCH, REFERENCE
        from ..opd_evolution_research.endpoint import measure
        assert sha(ARCH/'gold.jsonl')==REFERENCE
        gold={q['_key']:q['diagnosis'] for q in rows(ARCH/'gold.jsonl')}
        a['diagnosis_fixed_offline']=measure([gold[y['id']] for y in replies],[y['prediction'] for y in replies])
        a.update(n=len(replies),dev=len(replies),fit=len(expected.get('fit',[])),sha=sha(dest/'responses.jsonl'),
                 truncated=sum(not y['stop'] for y in replies),empty=sum(not y['content'].strip() for y in replies),
                 past192=sum(len(y['tokens'])>192 for y in replies))
        if train:
            from .training_check import verify
            a.update(verify(job,c,expected['fit']))
    return a
