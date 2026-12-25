import pytest

from scripts.experiments.tutor_bridge20.opinions import quoted, counts


def test_only_literal_quote_is_checked():
    assert quoted("修改｜原来16错了｜应为20", "16")
    assert not quoted("修改｜这一步｜16改成20", "16")
    assert not quoted("修改｜这一步｜16改成20｜16", "16")
    with pytest.raises(AssertionError):
        quoted("修改｜原来16错了｜应为20", "")


def test_successful_review_and_successful_repair_are_distinct():
    def pair(a,b,end=True):
        return dict(review_ok=a,repair_ok=b,first=b,second=b,ended=end,literal=True)
    t=counts([pair(False,True),pair(True,True,False),pair(True,False)])
    assert t["review"]==t["repair"]==2
    assert t["double"]==t["exact_ok"]==t["other"]==1
    assert t["exact_ended"]==0
