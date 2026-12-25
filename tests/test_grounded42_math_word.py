"""Check strict majority bounds, single token substitution and causal positions."""
import pytest
from scripts.experiments.grounded42 import math_word as mw
from scripts.experiments.grounded42 import EOS

def test_bound_can_be_negative_and_is_sharp():
    for p in [0.,.1,.25,.499,.5,.501,.7,1.]:
        assert mw.over(p)==pytest.approx(p-(1-p))
        for a in (0.,.2,.5,1.):
            assert mw.over(p)<=p-(1-p)*a+1e-12
        assert (mw.over(p)>0)==(p>.5)
    assert mw.over(.25)==-.50
    assert mw.over(.5)==0
    with pytest.raises(AssertionError):
        mw.over(float('nan'))
    with pytest.raises(AssertionError):
        mw.over(-1.)

class T:
    def decode(self,t,skip_special_tokens=True):
        return ''.join(chr(i) for i in t if i!=EOS)
    def encode(self,t,add_special_tokens):
        class Spell:
            ids=list(map(ord,t))
        return Spell

def test_single_token_swap_preserves_real_prefix_and_suffix():
    x=mw.after_swap(T(),list(map(ord,'49x+19'))+[EOS],3,'+','-')
    assert x['prior']=='49x' and x['following']=='19'
    assert x['token']==43 and x['other']==45

@pytest.mark.parametrize('i,a,b',[(3,'+','--'),(4,'+','-'),(3,'+','+'),(6,'+','-'),(-1,'+','-')])
def test_rejects_misalignment(i,a,b):
    with pytest.raises(AssertionError):
        mw.after_swap(T(),list(map(ord,'49x+19'))+[EOS],i,a,b)

def test_question_clustering_and_threshold_crossing():
    def row(q,p,m):
        return dict(q=q,image=False,depends=False,clean=dict(p=p),math=dict(p=m),state=dict(p=m))
    d=mw.paired([row('a',.49,.51),row('a',.7,.6),row('b',.82,.5)])
    assert d['arms']['math']['majority']==2
    assert d['arms']['state']['majority']==2
    x=d['changes']['math-clean']
    assert x['gained']==x['lost']==1 and x['win']==1 and x['loss']==2
    assert d['changes']['state-math']['ci']==[0.,0.]
    assert mw.paired([row('a',.5,.51)])['changes']['math-clean']['ci'] is None
    assert mw.paired([])==dict(n=0)
