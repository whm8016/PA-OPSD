"""Offline tests for a signed demonstration deck and its two independent readings."""
from copy import deepcopy
from pathlib import Path
import pytest
from scripts.experiments.tutor_demo_history20 import prepare, score
from scripts.experiments.tutor_demo_history20.cross import summary, matrix, agreement

def example():
    row=lambda n: dict(i=n,source=[],content='你上次用了公式',qid='26',image=False,replaced=(n!=6))
    d=[row(i) for i in range(1,117)]
    m=[str(x['i'])+' SO 练习答对。' for x in d if x['replaced']]
    return d,m

def test_manifest_frozen_references():
    _,data,pairs=prepare()
    assert sum(x['replaced'] for x in data)==115
    assert sum(x['image'] for x in data)==46
    assert len({p['i'] for v in pairs for p in v['people']})==16
    assert all(set(y['result'] for y in v['people'])=={'正确','错误'} for v in pairs)

def test_require_order_scope_exact_quote():
    d,m=example()
    assert score(d,m)[5]['i']==7
    for z in [m[:-1],m[::-1],['1 NA 文字不存在']+m[1:],['1 ZZ 练习答对。']+m[1:]]:
        with pytest.raises(AssertionError):score(d,z)
    assert score(d,['1 NA 你上次用了｜原因。']+m[1:])[0]['procedure']=='A'

def test_both_and_either():
    d,m=example()
    x,y=score(d,m),score(d,m)
    x[4]['procedure']=x[5]['procedure']=y[4]['procedure']='A'
    y[10]['procedure']='B'
    result=summary(agreement(x,y))
    assert result['both']==result['supported_but_assumed']==[5] and result['either']==[5,7]
    assert result['strict']['agreement']==114 and result['procedure']['agreement']==113
    y[1]['content']='改文'
    with pytest.raises(AssertionError):agreement(x,y)

def test_chance():
    assert matrix([('a','a'),('a','b'),('b','b'),('b','a')],'ab')['kappa']==0
    assert matrix([('a','a')],'ab')['kappa'] is None
    assert matrix([('a','b'),('b','a')],'ab')['kappa']==-1


def test_examples_anchored_to_confirmed_cases():
    from scripts.experiments.tutor_demo_history20.examples import ROOT, read, rows, cards
    examples=read(ROOT/'建议片段02.json')
    raw=rows(ROOT/'cross01/joint.jsonl')
    confirmed=cards(raw,examples)
    assert len(confirmed)==17 and not any(x['used_for_training'] for x in confirmed)
    assert all(z['excerpt'] in next(r['content'] for r in raw if r['i']==z['i']) for z in confirmed)
    bad=deepcopy(examples)
    bad[0][1]=700000
    with pytest.raises(AssertionError):cards(raw,bad)
    with pytest.raises(AssertionError):cards(raw,examples[1:])
