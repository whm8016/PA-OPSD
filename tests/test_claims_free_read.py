from scripts.experiments.tutor_claims.original import BEFORE, BADBEFORE, YES, NO
from scripts.experiments.tutor_claims.effects import pair
import pytest

def test_claim_scope():
    for s in ['上次没做对的','上回没有答对的那道题 ', '选错了的那道题']:
        assert BADBEFORE.search(s) and not BEFORE.search(s)
    assert BEFORE.search('做对的那道题 ')
    assert not BADBEFORE.search('没有做错的')
    assert YES.match('这道题里你答对了')
    assert NO.match('里面你没有做对')
    assert not YES.match('这道题里你没有做对')

def test_paired():
    p=[dict(qid='x',key=i,both=i>0) for i in range(2)]
    assert pair(p,p)['win']==0
    with pytest.raises(AssertionError):pair(p,p[::-1])
