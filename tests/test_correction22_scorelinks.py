import pytest
from scripts.experiments.correction22.scorelinks import mean,direction,split,pair,NAMES

def row(i,error=0,progress=1,mean=3,history=4,bad=0):
    return dict(i=i,error=error,progress=progress,mean=mean,history_score=history,unsupported=bad,
                direct=False,transfer_end=False,process=bad,flip=False,guided_end=False,capped=False)

def test_missing_mean_and_independent_overall():
    assert mean(None) is None
    assert mean(dict(zip(NAMES[1:],[1,2,3,4,5])))==2.5
    with pytest.raises(AssertionError):mean(dict(zip(NAMES[1:],[1,2,3,4,0])))
    assert direction(3,None)==direction(None,3)=="missing"

def test_nonidentical_behaviors_with_scores():
    a=[row(0,bad=True),row(1,mean=None,history=None,bad=True)]
    b=[row(0,1,0,4,2),row(1,mean=2)]
    assert split(a)["unsupported"]==dict(n=1,total=2,field="history_score",high=1,mean=4)
    p=pair(a,b,["one","two"])
    assert p["scores"]["error_loss"]=={"below":1}
    assert p["scores"]["unsupported_gain"]=={"above":1,"missing":1}
    with pytest.raises(AssertionError):pair(a,b[::-1],["one","two"])
