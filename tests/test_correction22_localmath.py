import pytest
from scripts.experiments.correction22 import localmath as m
from scripts.experiments.correction22.revisit import effects

def test_independent_positions():
    assert len(m.PAIRS)==21 and len(m.SKIP)==8
    assert not (m.PAIRS.keys()&m.SKIP.keys())
    for i,(k,s,a,note) in m.PAIRS.items():
        assert s!=a and s not in note and a not in note
        original="小同学，先看这里，"+s+"。后文。"
        ids=m.encode(original)
        ex=m.contrast(ids,s,a)
        p=ex["k"]
        left,right=ex["range"]
        assert left<=p<right and ex["new"]!=ex["old"]==ids[p]
        assert m.engine().decode(ids[:p],skip_special_tokens=False)==ex["retained"]
        assert original[slice(*ex["chars"])]==s

def test_duplicate_or_absent():
    original=m.encode("先写算式。再看算式。")
    for s in ("算式","题意"):
        with pytest.raises(AssertionError):m.contrast(original,s,"未知数")

def test_different_denominators():
    task=[dict(i=i,question=str(i),public=[{"content":"单选题"+("image_0" if i==1 else "")}]) for i in range(4)]
    table=[dict(i=i,will_score=i<2,image=i==1) for i in range(4)]
    raw=[dict(i=i,q=str(i),primary=t,secondary=t+.5,kd=.1,public=-1.,teacher=0.,generic=0.,feedback=t)
           for i,t in enumerate((1.,-.5))]
    ans=m.effects(raw,task,table)
    assert ans["all"]["feedback_over_generic"]["mean"]==.25
    assert ans["all"]["feedback_over_generic"]["whole"]==.125
    assert ans["text"]["feedback_over_generic"]["whole_n"]==3
    assert ans["image"]["feedback_over_generic"]["whole_n"]==1

def test_supplement_ignores_untrained_cases_in_online_union():
    def pair(i,delta,source):
        return dict(i=i,sources=source,margins=dict(base=0.,ce=delta,mix=1.,kl=0.))
    raw=[pair(0,1,["relation"]),pair(1,2,["relation","ce"]),pair(2,3,["mix"])]
    ids=["11","22","33"]
    assert effects(raw,ids,"relation")["ce"]["conditional"]["mean"]==1.5
    assert effects(raw,ids,"union")["ce"]["conditional"]["mean"]==2.5
    assert effects(raw,ids,"ce")["ce"]["conditional"]["mean"]==2.
