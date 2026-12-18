"""Offline regression tests for first-citation analysis, bounded pairing and equation checks."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from scripts.experiments.study_cards.citation_alias.analysis import (
    classify,
    exact,
    summarize,
)
from scripts.experiments.study_cards.math_content.compare import contrast
from scripts.experiments.study_cards.math_content.exact_refs import identify, match
from scripts.experiments.study_cards.math_content.source_check import calc, equations

INFO = {
    "current": {"G": "201", "W": "205", "N": "202", "R": "111"},
    "map": {"121": "200", "134": "204"},
    "success": "121",
    "wrong": "134",
    "good": ["121", "126"],
    "bad": ["134", "131"],
    "qid": "111",
    "old_q_on_card": True,
}


@pytest.mark.parametrize(
    "variant,text,label,back",
    [
        ("R", "回看[121]。", "good", "121"),
        ("R", "[200]", "outside", "200"),
        ("G", "先做[201]再[200]", "current", "201"),
        ("G", "看[121]和[204]", "outside", "121"),
        ("G", "先[204]、后[200]", "wrong", "134"),
        ("W", "[126]", "other_good", "126"),
        ("W", "[131]", "other_wrong", "131"),
        ("G", "[111]", "prior_same", "111"),
        ("N", "[200]", "good", "121"),
        ("G", "[200,204]、[12", "none", None),
        ("R", "[111]", "current", "111"),
    ],
)
def test_first(variant, text, label, back):
    assert classify(INFO, variant, text) == (label, back)


def test_sign_flip():
    for x in ([1, -2, 0, 2], [0, 0], [3, 1, -4, 1, 1]):
        ws = [
            sum(a * b for a, b in zip(x, sg, strict=True))
            for sg in product([-1, 1], repeat=len(x))
        ]
        assert exact(x) == sum(abs(s) >= abs(sum(x)) for s in ws) / len(ws)


def test_all_denominator():
    def observation(v):
        return {"type": v, "back": v, "text": v, "length": 4}

    def person(g, w):
        return {
            "G": observation(g),
            "W": observation(w),
            "R": observation("none"),
            "N": observation("current"),
            "qid": "9",
        }

    x = summarize(
        [person("good", "wrong"), person("none", "none"), person("wrong", "outside")]
    )
    assert x["primary"]["mean"] == pytest.approx(1 / 6)
    assert x["primary"]["wtl"] == [1, 1, 1]
    assert x["primary"]["p"] == 1


def response(i, flag, value, refs, arm):
    return {
        "id": str(i),
        "i": i,
        "qid": "9",
        "text": refs,
        "arm": arm,
        "flag": flag,
        "score": None if value is None else [value] * 6,
        "good": ["2", "3"],
        "backed": True,
    }


def test_paired_weights_and_missing():
    rows = [
        response(1, "no_explicit_error", 4, "[2]", "x"),
        response(1, "error", None, "[2]", "y"),
        response(1, "no_explicit_error", 2, "[2]", "z"),
        response(2, "no_explicit_error", 4, "[2]", "x"),
        response(2, "error", 2, "[2]", "y"),
        response(3, "unclear", 5, "[2]", "z"),
    ]
    summary, pairs = contrast(rows)
    assert summary["n"] == 2
    np.testing.assert_allclose(np.array(summary["bounds"])[:, 4], [0, 2])
    np.testing.assert_allclose(
        [p["delta"] for p in pairs], [p["delta"] for p in match(rows)]
    )
    assert summary["positive"] == 1


def test_exact_order_and_duplicates():
    a = response(1, "no_explicit_error", 3, "[9][3][2][3]", "x")
    assert identify(a) == ("3", "2", "3")
    for t in ("[3][2]", "[2][3][3]"):
        assert not match([a, response(1, "error", 1, t, "y")])


def test_arithmetic_checks():
    assert not list(equations("7 ÷ 2 = 3 …… 1（商3余1）。"))
    assert not list(equations(r"$$20\div 3=6\cdots \cdots2$$"))
    assert not list(equations("2 × 女生人数 - 3 = 27"))
    assert (
        next(iter(equations(r"$$( 2014\div 22\div2 )\times 2+2=2012$$.")))["equal"]
        is False
    )
    assert next(iter(equations("（2014÷2−2）×2＋2＝2012。")))["equal"] is True
    assert calc("1/3+1/6") == Fraction(1, 2)
    with pytest.raises(ValueError):
        calc("foo()")
