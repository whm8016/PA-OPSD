"""Numerical checks for directional and exposure accounting without any network client."""
import itertools
import pytest
import torch
from scripts.experiments.correction22.influence import possible_ce,forces,report

def row(**mods):
    return dict(dict(accepted=True,binding="a",new=0,old=1,cut=0,ce_length=24,target="abc",
        student_new=.01,student_old=.21,kl_local=-.052,observer_gap=3e-6),**mods)

@pytest.mark.parametrize("a,b",[(.01,.21),(.52,.23),(.1,.1),(.98,.019),(.00001,.00003)])
@pytest.mark.parametrize("d",[.0,.0625,.25,1.0])
def test_ends(a,b,d):
    logs=torch.tensor([a,b,.33*(1-a-b),.67*(1-a-b)],dtype=torch.double).log()
    lo,hi=possible_ce(a,b,d)
    found=[]
    for delta in itertools.product((-d,0,d),repeat=4):
        p=torch.softmax(logs+torch.tensor(delta,dtype=torch.double),0)
        found.append(1.-p[0]+p[1])
    assert float(min(found))==pytest.approx(lo,abs=1e-12)
    assert float(max(found))==pytest.approx(hi,abs=1e-12)

def test_ce_horizon():
    a=row()
    force=forces(a,a)
    assert force["reverse_kl"] and force["reverse_mix"]
    assert force["mix_first"]>0 and force["cutoff"]>.5
    assert forces(a,a,.25)["uncertain_mix"]
    assert not forces(a,a,.25)["reverse_mix"]
    assert forces(row(ce_length=1),row(ce_length=1))["positive_mix"]

def test_same_binding_only():
    with pytest.raises(AssertionError):
        forces(row(),row(binding="b"))
    with pytest.raises(AssertionError):
        forces(row(),row(target="other"))

def test_empty():
    assert report([])["n"]==0 and report([])["median_length"] is None
