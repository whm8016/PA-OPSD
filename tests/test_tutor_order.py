from pathlib import Path
import ast
from scripts.experiments.tutor_order.study import (
    dataset,exposed,hits,elements,material,facts,check_choice,check_step,decision,holm3,rows,read,Tokenizer,TOK,
    pools,composed
)
import pytest
B=Path('outputs/pa_opsd/tutor_order_20261217_r1')
def test_identical_material_and_splits():
    train,hold,reasons=dataset(B)
    assert len(train)==16 and len(hold)==19
    assert train==rows(B/'fit01_in/train.jsonl')
    assert not {t['i'] for t in train}&{int(i) for i in read(B/'veto.json')['exclude']}
    excluded=exposed([e for t in hold for e in elements(t)])
    assert not any(hits(e,excluded) for t in train for e in elements(t))
    tok=Tokenizer.from_file(str(TOK))
    for t in train:
        for order in ('HMQ','MHQ'):
            assert tok.encode(''.join(t['parts'][k] for k in order),add_special_tokens=False).ids==sum([t['seq'][k] for k in order],[])
def test_feedback_is_directional():
    t=dict(i=2,seq={'H':[1,2],'M':[3,4],'Q':[5]},spans={'H':[1,2],'M':[1,2]})
    x=dict(i=2,losses=[[88,1,88,3,0,0],[77,1,77,1,0,0]],scores=dict(HH=1,MH=3,MM=1,HM=1),harm_h=0,harm_m=2,choice='M')
    assert check_choice(t,x)=='M'
    with pytest.raises(AssertionError):check_choice(t,dict(x,choice='H'))
def test_padding_and_eos():
    first=dict(seq={'H':[3],'M':[4],'Q':[5]});second=dict(seq={'H':[1,2],'M':[3],'Q':[4]})
    z=dict(lr=1e-5,err=0.,norm=1.,loss=1.,j=1,ids=[1,2],labels=[[-100,3,4,5,151645],[3,1,2,4,151645]],
        weights=[[0,.125,.125,.125,.125],[.1]*5],gn=[[0,1,1,1,1],[1]*5],part=[[1,1,2**.5],[1,2**.5,2**.5]],tokens=9)
    check_step(z,{1:first,2:second},{'1':'H','2':'M'})
    z['labels'][0][-1]=3
    with pytest.raises(AssertionError):check_step(z,{1:first,2:second},{'1':'H','2':'M'})
def test_no_admission_with_regression():
    t={k:dict(ok=3,use=2,math=1,direct=0) for k in ('history3','math3','fixed3','live3')}
    t['live3']['ok']=5
    assert decision(t)['pass_screen']
    t['live3']['direct']=1
    assert not decision(t)['pass_screen']
    assert holm3(dict(a=.02,b=.03,c=.2))==dict(a=.06,b=.06,c=.2)
