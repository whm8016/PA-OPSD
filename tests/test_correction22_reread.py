"""Exercise text matching, sign convention, uncertainty and offline rendering safety."""
import itertools
import json
import pytest
from scripts.experiments.correction22 import reread as r,repeat_check as a

def sample(i,m,**kw):
    return {"id":str(i),"i":i,"qid":"q","reply":"原文"+str(i),**{k:k in m for k in r.LABELS},**kw}

def test_repeated_read_same_person():
    p=[sample(0,["error"]),sample(1,["flip"])]
    q=[sample(0,["error"]),sample(1,["error"])]
    v=r.agreement(p,q)
    assert v["error"]==dict(earlier=1,new=2,both=1,n=2,same=1,changed=[2])
    assert v["flip"]["changed"]==[2]
    with pytest.raises(AssertionError):r.agreement(p,list(reversed(q)))

@pytest.mark.parametrize("key",["i","qid","id","reply"])
def test_cannot_swap_samples_or_silently_change_text(key):
    p=sample(0,[])
    with pytest.raises(AssertionError): r.agreement([p],[dict(p,**{key:"changed"})])

def test_effect_sign(monkeypatch):
    monkeypatch.setattr(r,"bootstrap",lambda vals,ids:(list(vals),list(ids)))
    s={k:[sample(0,["error"] if k=="mix" else [])] for k in r.SIGN}
    out=r.interaction(s,"error")
    assert out["value"]==1 and out["ci"]==([1],["q"])
    s["ce"][0]["error"]=True
    assert r.interaction(s,"error")["value"]==0

def test_dispute_bounds_keep_all_cases():
    for a1 in itertools.product((True,False),repeat=3):
        for a2 in itertools.product((True,False),repeat=2):
            v=a.contradiction(a1,a2)
            diffs={int(j)-int(i) for i in a1 for j in a2}
            assert (v["lower"],v["upper"])==(min(diffs),max(diffs))
            assert v["gone"]==(diffs=={-1})
            assert v["added"]==(diffs=={1})
            assert v["dispute"]==(len(diffs)>1)

def test_absolute_transitions(monkeypatch):
    monkeypatch.setattr(a,"bootstrap",lambda v,ids:[min(v),max(v)])
    z=a.score_diffs([True,True,False,True],[False,False,True,True],["q","q","q","s"])
    assert (z["gone"],z["added"],z["net"],z["same"])==(2,1,-1,1)
    with pytest.raises(AssertionError):a.score_diffs([1],[1],[])

def test_no_markup_in_data(tmp_path):
    cases=[{"reply":"</script><img src=x onerror=1> & 二"}]
    a.render(cases,tmp_path)
    src=(tmp_path/"两轮原答.html").read_text("utf8")
    data=src.split('type="application/json">',1)[1].split("</script>",1)[0]
    assert "<" not in data and json.loads(data)==cases
    with pytest.raises(AssertionError):a.render(cases,tmp_path)
