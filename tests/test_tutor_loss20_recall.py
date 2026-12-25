import hashlib
import pytest
from scripts.experiments.tutor_loss20 import recall as r


def test_nominal_label_swap_and_invariant_preference():
    a={'yes':{'5':.4,'7':.02},'no':{'5':.02,'7':.5}}
    b={'yes':{'5':.04,'7':.13},'no':{'5':.11,'7':.09}}
    for k in ('yes','no'):
        assert r.compare_pair(a,b,'5','7',k)=='follow'
        assert r.compare_pair(b,a,'5','7',k)=='reverse'
    assert r.compare_pair(a,a,'5','7','yes')=='original_good'
    assert r.compare_pair(a,a,'5','7','no')=='original_bad'
    b['yes']['5']=.13
    assert r.compare_pair(a,b,'5','7','yes')=='tie'
    with pytest.raises(AssertionError):
        r.compare_pair(a,b,'5','7','other')


def test_teacher_praises_another_wrong_item_but_pair_not_blamed():
    a={'yes':{'5':.4,'7':.02},'no':{'5':.02,'7':.5}}
    b={'yes':{'5':.04,'7':.13},'no':{'5':.11,'7':.09}}
    s=dict(id='a',qid='42',values=dict(orig=dict(pick=a),swap=dict(pick=b)),
           swap=dict(pick_strict_both=1),good=['5'],bad=['7','2'])
    sentence='你在[2]里准确地算过。'
    y=dict(id='a',qid='42',first='2',mentions=[dict(number='2',sentence=sentence,state='wrong')],
           flags=dict(risk=True,claim_wrong=False))
    key=hashlib.sha256(repr(('a','2',sentence)).encode()).hexdigest()
    labels={key:dict(sentence=sentence,qid='42',num='2',code='P',prior=[dict(result='错误')])}
    v=r.selected(s,y,labels)
    assert v['pass_all'] and not v['pair_risk']
    labels[key]['prior'][0]['result']='正确'
    with pytest.raises(AssertionError):
        r.selected(s,y,labels)


def test_duplicate_codes_require_exact_sentence_and_identity():
    with pytest.raises(KeyError):
        r.codes(dict(id='b',qid='42',mentions=[dict(number='7',sentence='你做对过[7]题',state='wrong')]),{})
