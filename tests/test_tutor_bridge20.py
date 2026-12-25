"""Structural tests only. No rewrite output or verdict is read by these tests."""
from copy import deepcopy
import pytest
from scripts.experiments.tutor_bridge20 import P,W,rows,make,table,outcome,ARMS

def mock():
    source=rows(P/'panel.jsonl')
    cases=rows(W/'cases.jsonl')
    data=[]
    for r in source:
        data.append(dict(**r,scores={k:dict(p=.3 if k=='clue' else .5) for k in ARMS}))
    entries=[dict(i=y['i'],original_i=y['original_i'],arm=k,qid=y['qid'],clean=y['clean'],
                  both=y['own'] and y['dk'],strict=k=='clue') for y in cases for k in ARMS]
    return source,cases,data,entries

def test_threshold():
    assert outcome(-1e-6,True,True)==('flat','both')
    assert outcome(1.1e-6,False,False)==('higher','neither')
    assert outcome(-1.1e-6,False,True)==('lower','second')

def test_cross():
    args=mock()
    merged=make(*args)
    s=table(merged)
    assert s['main']['lower']['first']==37 and s['clean']['lower']['first']==18
    assert s['both']['flat']['neither']==28
    with pytest.raises(AssertionError):table(merged[1:])

@pytest.mark.parametrize('condition',['prompt','id','miss','cut','stale','raw'])
def test_bad_input(condition):
    a,b,d,e=mock()
    if condition=='prompt':b[0]['comments']['clue']='x'
    if condition=='id':b[0]['id']='bad'
    if condition=='miss':e.pop()
    if condition=='cut':b[0]['cut']=len(b[0]['old_tokens'])
    if condition=='stale':e[0]['clean']=not e[0]['clean']
    if condition=='raw':b[0]['old_tokens'][0]=-1
    with pytest.raises(AssertionError):make(a,b,d,e)
