"""Matched continuation from the joint-42 student, keeping the SFT420 teacher fixed."""
from pathlib import Path
from ..dk_joint42 import (R as J, SRC as JS, PRE, PIN, PRIOR, TEACHER, G, DEVICES,
                          START, CFG, dump, load, rows, lines, sha, read, PANEL, qid, header, card, hidden)
R=J.parent/'grounded42_20261220_r1'
SRC=Path(__file__).parent
ARMS=('rawce','clean','cleance','math','state','evolve')
EXTENDED=(*ARMS,'trim','process')
CE={'rawce','cleance'}
EOS=151645

def inputs():
    a,dev=load()
    b=rows(J/'b.jsonl')
    st=read(PANEL)
    parent=read(G/'uniform/config.json')
    assert sha(PANEL)==read(J/'plan.json')['panel']
    assert len(set(parent['ids']))==420 and set(st['fit'])<=set(parent['ids'])
    assert [x['id'] for x in b]==[x['id'] for x in a]==st['fit'] and len(set(st['fit']))==128
    assert [x['id'] for x in dev]==parent['dev'] and len(set(st['dev']))==140 and set(st['dev'])==set(parent['dev'])
    assert not {k.split('|')[0] for k in parent['ids']}&{k.split('|')[0] for k in parent['dev']}
    assert not set(map(qid,b))&set(map(qid,dev))
    assert len(set(map(qid,b)))==57 and len(set(map(qid,dev)))==92
    assert sum(x['content']!=y['content'] for x,y in zip(a,b,strict=True))==115
    assert all(all(x[k]==y[k] for k in ('id','public','teacher','prediction')) for x,y in zip(a,b))
    for x in b+dev:
        t=header(x).split('时间: ')[-1].splitlines()[0]
        assert all(h.split('时间: ')[-1].splitlines()[0]<t for h in card(x)['可引用历史'])
    return a,b,dev

def fixture(arm):
    _,b,_=inputs()
    assert arm in EXTENDED
    if arm=='rawce': return b
    name='clean' if arm=='cleance' else arm
    path=R/'targets'/f'{name}.jsonl'
    assert sha(path)==read(path.with_suffix('.json'))['sha']
    z=rows(path)
    for x,y in zip(z,b,strict=True):
        assert all(x[k]==y[k] for k in ('id','public','prediction'))
        assert x['content'].strip() and '<|' not in x['content']
        if name in ('clean','trim'): assert x['teacher']==y['teacher']
        if name=='trim':assert y['content'].startswith(x['content'])
    if name not in ('clean','trim'):
        assert [r['content'] for r in z]==[r['content'] for r in fixture('clean')]
    return z
