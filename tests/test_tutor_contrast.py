from scripts.experiments.tutor_contrast.score import ARMS,eligible
def cases():
    return [dict(i=i,arm=a,boundary=i==3,ok=i!=2 or a=='pair') for i in [1,2,3] for a in ARMS]

def test_eligibility():
    assert eligible(True,cases())['advance']
    assert not eligible(False,cases())['advance']
    for arm in ('general','plain','single'):
        data=cases()
        next(r for r in data if r['i']==2 and r['arm']==arm)['ok']=True
        assert not eligible(True,data)['advance']

def test_boundary():
    u=cases()
    next(r for r in u if r['i']==3 and r['arm']=='pair')['ok']=False
    assert not eligible(True,u)['advance']
    assert eligible(True,[r for r in u if r['i']!=3])['advance']

def test_incomplete():
    import pytest
    with pytest.raises(AssertionError):eligible(True,cases()[1:])
