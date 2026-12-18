from scripts.experiments.tutor_frontier.task import calc, contrast, prompt
from scripts.experiments.tutor_frontier.prepare import record, stem
from scripts.experiments.tutor_frontier.score import rates, binary, compare
import numpy as np
import pytest


def test_two_identical_equations_opposite_meanings():
    speed = record("s", "速度85，时间2", "求路程", "85*2", 170, "demo")
    total = record("a", "85本书又增加了2本书", "求总数", "85+2", 87, "demo")
    p, q = contrast(speed,"+"), contrast(total,"*")
    physical = lambda x: (x["a"],x["sym"],x["b"],x["rhs"])
    assert list(map(physical,p)) == list(map(physical,q[2:]+q[:2]))
    assert [calc(x["a"],x["sym"],x["b"]) == x["rhs"] for x in p] == [1,0,1,0]
    assert prompt(p[0]) != prompt(p[1])
    assert prompt(p[0], True) == prompt(p[1], True)
    for x in p:
        assert prompt(x) == prompt(dict(x, uid="label", op="-", key="target", id="wrong"))
    assert record("s","speed","distance","85*2",87,"demo") is None
    assert record("s","speed","distance","85/2",42,"demo") is None
    assert stem("Bob has 14 apples")==stem("Bob has 38 apples")


def test_public_denominator_and_strict_token():
    keys=[dict(ids=list("abcd"),op="+")]
    raw={k:dict(tokens=[j],logit=z,mass=.96,raw=y)
         for j,(k,z,y) in enumerate(zip("abcd",[1,1,-1,-1],[32664,4,28726,28726]))}
    result, yes, z=rates(keys,raw,False)
    assert result["ok"]==1 and result["strict"]==0 and result["outside"]==1
    raw["b"]["logit"]=-.2
    assert rates(keys,raw,False)[0]["instability"]==1
    with pytest.raises(AssertionError):
        rates(keys,raw,True)
    np.testing.assert_almost_equal(binary([1,0],[1,0])["macro_f1"],1)


def test_clustered_not_independent_seeds():
    result=compare([[1,1,0],[0,0,1]],["x","x","y"])
    assert result["clusters"]==2 and result["mean"]==.5 and result["ci"]==[.5,.5]

def test_disjoint_pair_and_opposite_target():
    from scripts.experiments.tutor_frontier.paired import matched, draws
    x=dict(a=18,b=4,op='-',wrong='+')
    y=dict(a=18,b=4,op='+',wrong='-')
    assert matched([x,y,dict(x, b=5),dict(y,wrong='*')])==[(0,1)]
    w=next(draws(['x','x','y'],np.random.default_rng(22),n=100))
    assert w.shape==(100,3) and (w[:,0]==w[:,1]).all()
    np.testing.assert_allclose(w.sum(1),1)


def test_all_goals_change_only_the_question():
    from scripts.experiments.tutor_frontier.bridge import SPEC
    from scripts.experiments.tutor_frontier.task import calc
    ids=set()
    for row in SPEC.strip().splitlines():
        key,a,b,u,g,v,h=row.split()
        assert key not in ids and g!=h and u!=v
        ids.add(key)
        answers=[calc(int(a),op,int(b)) for op in (u,v)]
        assert answers[0]!=answers[1] and all(t.denominator==1 for t in answers)
    assert len(ids)==24


def test_rank_ties_use_the_same_review_count():
    from scripts.experiments.tutor_frontier.errors import quota
    np.testing.assert_allclose(quota(np.array([-6.,-1.,-1.,2.]),2),[1,.5,.5,0])


def test_selector_exposes_weak_examples_and_repeats_seed():
    from scripts.experiments.tutor_frontier.selection import choose
    xs=[dict(op=o) for o in '+-*/' for _ in range(48)]
    z=np.tile([1,1,-1,-1],(len(xs),1))
    first=choose(xs,97,z)
    assert first==choose(xs,97,z)
    excluded=next(i for i in range(48) if i not in first)
    z[excluded,1]=-1
    second=choose(xs,97,z)
    assert len(second)==len(set(second))==96
    assert excluded in second and len(set(second)-set(first))==1
    assert len(set(choose(xs,97,None)))==96


def test_step_counts_contradictions_and_removes_ambiguous_for_sensitivity_only():
    from scripts.experiments.tutor_frontier.score import transfer
    inputs=[dict(id=j,q="Question",step="ABCCD"[j]) for j in range(5)]
    labels={j:dict(correct=bool(j%2)) for j in range(5)}
    responses={j:dict(logit=2*(j%2)-1) for j in range(5)}
    out=transfer(inputs,labels,responses)
    assert out["all"]["n"]==5 and out["unambiguous"]["n"]==3
    assert out["unambiguous"]["auroc"]==1
