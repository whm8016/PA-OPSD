"""Small synthetic checks for the two normalization levels and batch accounting."""
import copy,math
import pytest
from scripts.experiments.correction22.account import positional
from scripts.experiments.correction22.balance import terms,measures
from scripts.experiments.correction22.notes import parse

def test_arm_losses():
    sample={"prompt":[4,5],"tokens":[7,8,9],"k":1,"gold":[7,12,13,14,15],
            "kl_path":[7,8],"i":2,"step":1,"accepted":True,
            "ce":dict(count=4,weights=.5,first_index=2,masked=1,raw=2,loss=.25,gradient=[0.,1.,2.,0.,4.]),
            "kl":dict(count=1,weights=.5,first_index=2,masked=1,raw=1,loss=.125,gradient=[0.,.1]),
            "loss":.375}
    x=positional(sample,"mix")
    assert x["draft"]==3 and x["ce"]["active"]==4 and x["ce"]["nonzero"]==3 and x["kl"]["nonzero"]==1
    assert x["ce"]["multiplier"]==.5/(4*4) and x["kl"]["multiplier"]==.5/4
    for field in ("first_index","masked","count","loss"):
        err=copy.deepcopy(sample)
        err["ce"][field]+=1
        with pytest.raises(AssertionError):positional(err,"mix")
    sample["kl"]["gradient"][0]=1e-4
    with pytest.raises(AssertionError):positional(sample,"mix")

@pytest.mark.parametrize("c,k",[((4,0),(-2,3)),((2,1),(1,2)),((0,-2),(1,0)),((1,0),(-1,0))])
def test_contributions(c,k):
    # c and k each already carry 1/2.
    cu,kv=math.hypot(*c),math.hypot(*k)
    joined=math.hypot(c[0]+k[0],c[1]+k[1])
    trial=terms(dict(ce_norm=cu,kl_norm=kv,cosine=(c[0]*k[0]+c[1]*k[1])/(cu*kv),
                 grad=joined,joint_check=joined,n=4,batch=1,accepted=1,clip=1.,student_change=.1))
    for t in trial["checks"]:
        w=t["weight"]
        g=[2*w*p+2*(1-w)*q for p,q in zip(c,k)]
        assert t["against_ce"]==pytest.approx(sum(x*2*y for x,y in zip(g,c)))
        assert t["against_kl"]==pytest.approx(sum(x*2*y for x,y in zip(g,k)))
    assert measures([trial])["negative"]==int(trial["cosine"]<0)

def test_require_qualitative_approval():
    assert set(parse("24P retained an earlier mistake\n26Y supported implication"))=={24,26}
    for s in ("","4Y ok","2Y serial\n2P retained","18Q algorithm","approve all"):
        with pytest.raises(AssertionError):parse(s)
