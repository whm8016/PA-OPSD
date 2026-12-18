from pathlib import Path
import ast
from collections import Counter
from scripts.experiments.tutor_twins.audit import overlap
from scripts.experiments.tutor_twins.score import explicit,summary,gate
from scripts.experiments.tutor_twins.panel import group,PAIRS,ARMS,shuffled,panel,facts,q,elements
from scripts.experiments.tutor_repair.task import rows,read
from scripts.experiments.tutor_separate.score import grade
B=Path('outputs/pa_opsd/tutor_twins_20261217_r1')

def test_old_polarity():
    assert explicit("旧题[111]你答对了。","111",True)
    assert not explicit("旧题[111]你没答对。","111",True)
    assert explicit("之前[111]没做对。","111",False)
    assert not explicit("[222]做对了。[111]也类似。","111",True)
    assert not explicit("[222]做对了，[111]也类似。","111",True)

def test_distinct_same_record():
    source,ts=group()
    assert len(source)==11 and len(ts)==24
    assert not {q(e) for t in source for e in t['context']}&{q(e) for t in ts for e in elements(t)}
    z=overlap(ts,shuffled(ts))
    assert len({v['current'] for v in z})==17
    assert sum(x['clean'] for x in z)==14
    assert {x['i'] for x in z if x['seen']}=={208,149}
    assert {x['i'] for x in z if x['peer_seen']}=={288,378,353,186}
    assert all(x['shuffle'] not in (x['peer'],x['current'],x['anchor']) for x in z)

def test_every_actual_prompt():
    a=panel(B)
    assert len(a['replay'])==8
    for k in ARMS:
        assert a[k]==rows(B/'fit01_in'/(k+'.jsonl'))
        for x,t in zip(a[k],a['plain'],strict=True):
            assert x['id']==t['id'] and x['public'][1]==t['public'][1]
            assert 'audit' not in x['public'][0]['content']
    for r,t in enumerate(a['pair']):
        body=t['public'][0]['content']
        assert body.startswith(a['anchor'][r]['public'][0]['content'])
        assert str(PAIRS[r//2][0]) in body

def stub():
    return [dict(i=i,anchor=str(i//2),name=k,target=(k=='pair' and i<4),explicit=True,limit=False,outside=False,**grade('O+'))
            for i in range(24) for k in ARMS]

def test_both_required():
    z=stub()
    assert gate(summary(z),z)['passed']
    v=next(x for x in z if x['name']=='pair' and x['i']==0)
    v['target']=False
    assert summary(z)['pair']['both']==1 and summary(z)['pair']['one']==1
    assert not gate(summary(z),z)['passed']

def test_new_leak_fails_even_if_count_same():
    z=stub()
    for x in z:
        if x['i']==(20 if x['name']=='pair' else 22):x.update(grade('D'))
    out=gate(summary(z),z)
    assert not out['passed'] and out['comparisons']['single']['new_leaks']==[20]

def test_missing_kept():
    z=stub()
    z[48].update(grade('?'))
    assert summary(z)['single']['n']==24
    assert not gate(summary(z),z)['passed']

def test_code_parses():
    for p in Path('scripts/experiments/tutor_twins').glob('*.py'):ast.parse(p.read_text('utf8'))
