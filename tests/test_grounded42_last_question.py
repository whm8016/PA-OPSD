"""The last question audit is a conditional teacher replay, not a generation test."""
import numpy as np
import pytest
from scripts.experiments.grounded42 import last_question as l

def test_uses_last_mark_not_last_sentence():
    text="一个数？\n  还剩几份？这是提示。"
    assert text[slice(*l.last(text))]=="还剩几份？"
    assert l.last('请写出算式。') is None
    assert l.last('式子 = ?')==(0,6)
    assert l.last('问题?')==(0,3)
    assert l.last("哪一步？\n还剩几份")==(0,4)
    assert l.last("？")== (0,1)

def test_touching_and_fully_contained_can_differ():
    s='先。几？再。'
    edges=[0,3,7,9,13,18]
    assert l.positions(s,edges)==(1,4)
    assert l.positions(s,edges,'inside')==(2,3)
    assert l.positions(s,[0,18],'inside') is None
    assert l.positions('下一句。',[0,12]) is None
    with pytest.raises(AssertionError):
        l.positions(s,[0,2,4])
    with pytest.raises(AssertionError):
        l.positions(s,edges,'other')

def test_offset_without_retokenizing():
    pieces=['几'.encode('utf8')[:1],'几'.encode('utf8')[1:],'份？'.encode('utf8')]
    code={b:c for c,b in l.byte_codes().items()}
    class Fake:
        def id_to_token(self,token):
            return ''.join(code[b] for b in pieces[token])
    assert l.offsets(Fake(),[0,1,2],'几份？')==[0,1,3,9]
    with pytest.raises(AssertionError):
        l.offsets(Fake(),[1,0,2],'几份？')

def test_stop_token_is_not_a_question():
    assert l.body([7,8,l.EOS])==[7,8] and l.body([7,8])==[7,8]
    for seq in [[],[l.EOS],[1,l.EOS,2]]:
        with pytest.raises(AssertionError):
            l.body(seq)

def test_mask_and_gradient_follow_boundaries():
    r=l.describe([2,3,4],np.array([7.,-2.,4.]),[False,True,False],(1,3),[0,1,2],2)
    assert r['change']==1 and r['covered']==1 and r['matched']==-1 and r['rest']==2
    assert r['common']==1
    with pytest.raises(AssertionError):
        l.describe([2,3,4],np.array([7.,-2.,4.]),[False,True,False],(1,3),[1,0,2],2)
    assert l.describe([],[],[],None,[],0) is None

def test_shift_and_log_probability_rechecked():
    t=dict(first=2,last=3,token_logit=[2,1],log_z=[3,3],lp=[-1,-2])
    r=dict(prompt=[10,11,12],sample=t)
    assert l.check_tape(r,'sample',2).tolist()==[-1,-2]
    t['first']+=1
    with pytest.raises(AssertionError):
        l.check_tape(r,'sample',2)
    t['first']-=1
    t['lp'][0]=-2
    with pytest.raises(AssertionError):
        l.check_tape(r,'sample',2)

def test_unmarked_questions_do_not_enter_the_paired_mean():
    def example(shift):
        return dict(positions=3,covered=1,common=0,change=shift,matched=shift,rest=0)
    a=dict(q="A",sample=dict(question=example(.1)),target=dict(instruction=example(.25)))
    b=dict(q="A",sample=dict(question=None),target=dict(instruction=example(99)))
    y=l.paired([a,b],"question","instruction")
    assert y['n']==1 and y['target_minus_sample']['mean']==pytest.approx(.15)
    assert l.paired([b],"question","instruction")=={'n':0}
