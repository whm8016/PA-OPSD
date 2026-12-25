"""The same conditioning prefix includes the location of the first different token."""
import itertools
import math

import pytest
from scripts.experiments.grounded42.same_prefix import alignment, compare_prefix


def test_all_short_pairs():
    words=[list(s) for n in range(1,5) for s in itertools.product((5,7),repeat=n)]
    for a,b in itertools.product(words,repeat=2):
        result=alignment(a,b)
        h=[j for j in range(min(len(a),len(b))) if a[:j]==b[:j]]
        assert result['same_context']==len(h)
        assert result['common']==sum(a[j]==b[j] for j in h)
        assert result['split']==next((j for j in h if a[j]!=b[j]),None)
    with pytest.raises(AssertionError):alignment([], [3])


def vector(p):
    l=[math.log(q) for q in p]
    return dict(log_z=[0.]*len(p),lp=l.copy(),token_logit=l.copy(),first=3,last=2+len(p))


def test_split_does_not_include_later_identical_tokens():
    ref=[5,3,6,0]
    actual=[5,2,6]
    p=dict(prompt=[9]*4,target=vector([.51,.41,.31,.9]),sample=vector([.51,.22,.71]))
    d=alignment(ref,actual)
    gap,w=compare_prefix(p,ref,actual,d['common'])
    assert not any(gap.values())
    assert w['margin']==pytest.approx(.19)
    assert d==dict(common=1,same_context=2,split=1)
    p['target']['log_z'][1]=.5
    gap,_=compare_prefix(p,ref,actual,d['common'])
    assert gap['log_z']==.5
    p['sample']['first']+=1
    with pytest.raises(AssertionError):compare_prefix(p,ref,actual,d['common'])


def test_first_word_and_missing_terminator():
    d=alignment([1,3],[2,3])
    assert d['same_context']==1 and d['split']==0
    assert alignment([1,2,0],[1,2])==dict(common=2,same_context=2,split=None)
    prompt=dict(prompt=[9]*4,target=vector([.26]),sample=vector([.26,.73]))
    _,u=compare_prefix(prompt,[1],[1,2],1)
    assert u is None
    _,u=compare_prefix(dict(prompt=[5]*4,target=vector([.55]),sample=vector([.2,.4])), [1],[2,1],0)
    assert u['sampled']==pytest.approx(.2) and u['goal']==pytest.approx(.55)
