"""Analytic, numerical and sign checks for the fixed-prefix CPU reanalysis."""
import math
import pytest
import torch
from scripts.experiments.correction22.directions import METHODS,vector,compare,sign,pairs,population


def dist(a,b):
    return sum(p*math.log(p/q) for p,q in zip(a,b,strict=True))


def vals(z,v):
    p=z.softmax(0).tolist()
    q=v.softmax(0).tolist()
    m=[(a+b)/2 for a,b in zip(p,q,strict=True)]
    return dict(forward=dist(q,p),reverse=dist(p,q),js=(dist(q,m)+dist(p,m))/2)


@pytest.mark.parametrize("a,b",[(0,2),(1,3)])
def test_centered_finite_difference(a,b):
    z=torch.tensor([1.,-2.1,2.7,3.4],dtype=torch.double)
    t=torch.tensor([1.2,2.9,-2.8,1.],dtype=torch.double)
    y=compare(z,t,a,b,6)
    diff=torch.zeros_like(z)
    diff[b]=1
    diff[a]=-1
    h=0.00001
    up=vals(z+diff*h,t)
    down=vals(z-diff*h,t)
    for k,m in y["measures"].items():
        assert m["value"]==pytest.approx(vals(z,t)[k],abs=1e-12)
        assert m["gain"]==pytest.approx((up[k]-down[k])/(2*h),abs=1e-8)
        assert m["mix"]==pytest.approx((m["gain"]+y["ce"])/2)
    assert y["measures"]["forward"]["matched"]==pytest.approx(y["measures"]["forward"]["mix"],abs=1e-14,rel=0)


def test_teacher_can_still_prefer_original():
    # The more heavily biased student is being moved towards a less biased teacher.
    z=torch.tensor([.02,.9,.08]).log()
    t=torch.tensor([.25,.55,.2]).log()
    d=compare(z,t,0,1)
    assert d["q"]["margin"]<0 and d["measures"]["forward"]["gain"]>0
    assert d["measures"]["forward"]["mix"] is None


def test_equal_probabilities_and_ties():
    z=torch.zeros(6,dtype=torch.double)
    d=compare(z,z,2,3,4)
    assert d["q"]["rank_new"]==1 and d["q"]["ties"]==6
    for m in d["measures"].values():
        assert sign(m["gain"])==0 and m["matched"] is None
        assert m["mix"]==pytest.approx(.125)


def test_contrast_and_ce_length():
    z=torch.zeros(4)
    t=torch.tensor([-1.,.6,0.,0.])
    s=compare(z,t,0,1,1)
    l=compare(z,t,0,1,40)
    assert s["measures"]["forward"]["mix"]>0>l["measures"]["forward"]["mix"]
    assert s["ce"]==40*l["ce"]
    assert sign(1e-10)==sign(-1e-10)==0
    assert sign(-.1)==-1 and sign(.7)==1
    assert pairs([1,0,-1,None],[ -1,0,1,1])==dict(n=4,paired=3,up=1,down=1,other=1)


def test_teacher_frozen_and_integrity():
    z=torch.zeros(4)
    with pytest.raises(AssertionError):vector(z,z.clone().requires_grad_())
    with pytest.raises(AssertionError):compare(z,z,1,1,2)
    with pytest.raises(AssertionError):compare(z,z,1,0,0)
    with pytest.raises(AssertionError):vector(z,z[1:])
    with pytest.raises(AssertionError):population([dict(i=1),dict(i=1)])
    with pytest.raises(AssertionError):vector(z,z+torch.inf)


def test_swapped_kl_differs_and_js_symmetric():
    p=torch.tensor([1.,0.,1.,2.,2.5])
    q=torch.tensor([-8.,4.,3.,1.,3.3])
    a=vector(p,q)
    b=vector(q,p)
    assert a["forward"][0]!=pytest.approx(a["reverse"][0])
    assert a["forward"][0]==pytest.approx(b["reverse"][0])
    assert a["js"][0]==pytest.approx(b["js"][0])
    for k in METHODS:
        assert a[k][2]<1e-12
        assert abs(float(a[k][1].sum()))<1e-12
