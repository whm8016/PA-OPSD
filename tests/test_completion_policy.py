from scripts.experiments.study_cards.completion_policy.freeze import choose, finished


def test_end():
    assert finished("想想看，能算出来吗？” \n")
    assert not finished("可以先算一算：")
    assert not finished("先想想。那你能")
    assert not finished("")


def test_bill():
    d = {
        "a": {"n": 192, "ends": False},
        "b": {"n": 192, "ends": False},
        "c": {"n": 156, "ends": True},
    }
    assert choose(d, "a", ["b"]) == ("a", ["a", "b"])
    assert choose(d, "a", ["b", "c"]) == ("c", ["a", "b", "c"])
    d["a"]["n"] = 191
    assert choose(d, "a", ["c"]) == ("a", ["a"])
    d["a"] = {"n": 192, "ends": True}
    assert choose(d, "a", ["c"]) == ("a", ["a"])
    assert choose(d, "a", ["c"], True) == ("c", ["a", "c"])
