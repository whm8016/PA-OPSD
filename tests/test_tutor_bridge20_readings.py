"""No generated responses needed to test the two-reader counts."""
import pytest

from scripts.experiments.tutor_bridge20.readings import ARMS, agree, counts


def test_agree_symmetry_and_marginal_imbalance():
    data = [(True, False), (False, False), (True, True), (False, False)]
    a = agree(data)
    b = agree([(y, x) for x, y in data])
    assert a == {"n": 4, "first": 2, "second": 1, "same": 3, "both": 1, "kappa": 0.5}
    assert b["first"] == 1 and b["kappa"] == a["kappa"]


def test_no_kappa_with_zero_marginal_variance():
    assert agree([(True, True)])["kappa"] is None
    assert agree([(True, False), (False, True)])["kappa"] == -1


def test_no_imputed_or_empty_votes():
    for x in ([], [(True, None)], [(False, "0")]):
        with pytest.raises(AssertionError):
            agree(x)


def test_same_subcohort_in_all_arms_and_no_missing_respondents():
    data = []
    for i in range(37):
        for arm in ARMS:
            x = dict(i=i, arm=arm, original_i=[59, 90][i] if i < 2 else i, clean=i < 18, strict=i % 2 == 0)
            data.append((x, dict(x, strict=i == 0)))
    result = counts(data)
    for arm in ARMS:
        assert result["main"][arm]["first"] == 19
        assert result["clean"][arm]["both"] == 1
        assert result["no_expressions"][arm]["both"] == 0
    with pytest.raises(AssertionError):
        counts(data[:-1])


def test_same_width_with_and_without_stop():
    from scripts.experiments.tutor_bridge20.ending import confirm

    base=dict(i=0, original_i=12, qid="20", arm="dk", key="123", clean=True,
              strict=True, suffix="answer", words=1, capped=False)
    raw=dict(content="answer",tokens=[2,7])
    assert confirm(base,base,raw,{7})["ended"]
    other=dict(base,capped=True,words=2)
    assert not confirm(other,other,raw,{8})["ended"]
    for bad in (other,dict(base,words=2),dict(base,key="other"),dict(base,suffix="x")):
        with pytest.raises(AssertionError):
            confirm(base,bad,raw,{7})
