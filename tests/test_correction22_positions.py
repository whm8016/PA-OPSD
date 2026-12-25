import copy, math
import pytest, torch
from scripts.experiments.correction22 import positions as pos
from scripts.experiments.correction22.loss import objective,inspect_gradient


@pytest.mark.parametrize("length",[1,6,23])
@pytest.mark.parametrize("which",["tail","pair"])
def test_effective_scale_after_backward(length,which):
    torch.set_num_threads(1)
    # Keep the detached teacher at the precision actually used by the training objective.
    teacher=torch.zeros((1,152064))
    if which=="tail":teacher[0,112]=math.log(152063)
    else:
        teacher.fill_(-100.)
        teacher[0,112:114]=0.
    def compute(k,n):
        logits=torch.zeros((n+2,152064),requires_grad=True)
        if k=="ce":
            kw=dict(targets=[112]*len(logits))
        else:
            kw=dict(teacher=teacher)
        raw,w=objective(logits,2,.5,k,**kw)
        w.backward()
        vec=inspect_gradient(logits,2,.5,k,**kw)
        vec.update(loss=float(w.detach()),raw=float(raw.detach()))
        return dict(i=0,batch=1,accepted=True,**pos.scalar(vec)),vec
    ce,piece=compute("ce",length)
    kl,_=compute("kl",1)
    x=pos.paired(ce,kl)
    # The derivative of -sum(q*log p) is sum(q)*p - q. A long float32 tail may shift sum(q).
    q=teacher.log_softmax(-1).exp().double()
    expected=math.sqrt(float((q.square().sum()-q.sum().square()/152064)/(1-1/152064)))
    if which=="pair":assert expected==pytest.approx(math.sqrt((.5-1/152064)/(1-1/152064)),abs=1e-10)
    assert x["first_ratio"]==pytest.approx(length*expected,rel=1e-4)
    assert x["whole_ratio"]==pytest.approx(math.sqrt(length)*expected,rel=1e-4)
    assert x["equal_position_ratio"]==pytest.approx(expected,rel=1e-4)
    for op in ("pre","miss","shape","norm","first"):
        d=copy.deepcopy(piece)
        if op=="pre":d["gradient"][0]=.5
        if op=="miss":d["gradient"][-1]=.0
        if op=="shape":d["shape"][1]-=1
        if op=="norm":d["logit_norm"]*=.5
        if op=="first":d["at_cut"]*=.5
        with pytest.raises(AssertionError):pos.scalar(d)


def test_magnitude_is_distinct_from_squared_magnitude():
    rows=[dict(i=j,kind="数学",n=1 if j==0 else 2,accepted=j==0,batch=1,
             squared=z*z,linear=z,loss=1.,error=0.) for j,z in enumerate([5.,1.,2.])]
    q=pos.concentration(rows)
    assert q["squared"]==25/30 and q["linear"]==5/8 and q["loss"]==1/3
    assert q["n"]==1/5 and q["median_batch"]==q["squared"]


def test_real_first_edit():
    rolls=pos.rows(pos.R/"mix_fit02/result/rollouts.jsonl")
    z=rolls[3]
    assert z["k"]==6 and z["accepted"]
    c,k=[dict(i=3,batch=1,accepted=True,**pos.scalar(z[field])) for field in ("ce","kl")]
    m=pos.paired(c,k)
    assert m["length"]==24 and m["first_ratio"]==pytest.approx(1.61791,abs=1e-5)
    assert m["whole_ratio"]<1 and m["equal_position_ratio"]<.068
    with pytest.raises(AssertionError):pos.paired(c,dict(k,k=7))
    with pytest.raises(AssertionError):pos.paired(c,dict(k,multiplier=.25))
