"""Property checks on anonymized tokens. No model or remote connection needed."""
from scripts.experiments.tutor_refresh import review
from scripts.experiments.tutor_separate.score import grade,exact
import copy,pytest

def test_refresh_guard(monkeypatch):
    txt='小同学，之前的[12]你做对了。你先加。'
    class Tok:
        def decode(self,y):return ''.join(map(chr,y))
    tok=Tok()
    y=list(map(ord,txt));k=len(y)-3
    raw=[dict(tokens=y,content=txt)]
    monkeypatch.setattr(review,'digest',lambda x:'a')
    monkeypatch.setattr(review,'rows',lambda x:raw)
    monkeypatch.setattr(review,'verify_output',lambda *a:None)
    monkeypatch.setattr(review,'facts',lambda t:(None,{'12'},set()))
    ts=[dict(i=2,traces=[dict(prefix=y[:k],step=[1]),dict(prefix=[1],step=[2,3]),dict(prefix=[1],step=[4,5])])]
    good=dict(sha='a',notes={'2':'说明'},edits=[dict(i=2,start=k,slot=1,target='先加')])
    trial=review.check(ts,None,good,tok)
    assert trial[0]['traces'][1]['step']==y[k:k+2] and ts[0]['traces'][1]['step']==[2,3]
    for patch in [dict(slot=0),dict(start=k+1),dict(target='先')]:
        with pytest.raises(AssertionError):review.check(ts,None,dict(good,edits=[dict(good['edits'][0],**patch)]),tok)
    with pytest.raises(AssertionError):review.check(ts,None,dict(good,sha='x'),tok)
    with pytest.raises(AssertionError):review.check(trial,None,good,tok)
    conflict=copy.deepcopy(ts);conflict[0]['traces'][0]['step']=y[k:k+1]
    with pytest.raises(AssertionError):review.check(conflict,None,good,tok)
    monkeypatch.setattr(review,'facts',lambda t:(None,set(),{'12'}))
    with pytest.raises(AssertionError):review.check(ts,None,good,tok)

def test_score():
    assert grade('O+')['use'] and not grade('HMA')['ok'] and grade('HMA')['math']
    assert exact(2,0)==.5 and exact(0,0)==1
