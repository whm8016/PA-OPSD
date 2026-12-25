"""Reproduce CPU checks, including counterexamples on the actual fixed fit data."""

import pytest
from scripts.experiments.tutor_evolve20 import (
    offline,
    division,
    screen,
    report,
    read,
    rows,
    sha,
)
from scripts.experiments.tutor_evolve20.__main__ import snapshot


@pytest.fixture(scope="module")
def measurements():
    return offline.generate()


def test_fixed_denominators(measurements):
    r, features, qs, pool, reject, hazards = measurements
    assert (r["visible"], r["completed"], r["observations"], r["n_outside"]) == (
        85,
        88,
        149,
        29,
    )
    assert r["wrong"] == {"W": 2, "R": 1, "P": 5, "S": 5}
    assert (len(features), len(qs), len(reject), len(hazards)) == (128, 57, 4, 27)
    assert sum(x["n"] for x in qs) == 128
    assert sum(x["families"]["division"]["scope"]["n"] for x in qs) == 26
    for family, stats in r["outcomes"].items():
        for mode in offline.MODES:
            m = stats[mode]
            assert m["tp"]["n"] + m["fp"]["n"] + m["fn"]["n"] + m["tn"] == 128
        for row in features:
            for h in row["results"][family]["hits"]:
                used = [x for x in pool[family] if x["i"] in h["sources"]]
                assert all(
                    row["id"] != x["id"] and row["cluster"] != x["cluster"]
                    for x in used
                )
                for axis in ("cluster", "template", "id"):
                    assert len(set(x[axis] for x in used)) == len(used)
    assert "i66" in report.render(r) and "i78" in report.render(r)
    assert report.question_table(qs).count("\n|") == 59


def test_positivity_anchors_and_alternatives(measurements):
    r, v, *_ = measurements
    old = r["outcomes"]["polarity"]
    assert old["broad"]["fp_indices"] == [8, 10]
    assert old["previous"]["tp"]["n"] == 9 and old["before_gate"]["tp"]["n"] == 11
    assert old["flag"]["tp"]["n"] == 10 and old["flag"]["fn_indices"] == [44]
    assert old["guard_only"] == old["flag"]
    assert v[38]["mentions"][0]["manual"] == "R"
    assert not v[66]["previous_trigger"] and v[66]["results"]["polarity"]["flag"]
    assert [m["flag"] for m in v[78]["mentions"]] == [None, "polarity"]
    assert r["outcomes"]["outside"]["flag"]["fn_indices"] == [74, 102, 113]
    assert all(y["false_actions"] == 0 for y in r["stress"].values())
    assert r["stress"]["conditional"]["unguarded"] == 126


def test_diagram_pair_and_figure_abstention(measurements):
    r, v, *_ = measurements
    assert r["outcomes"]["diagram"]["flag"]["tp_indices"] == [45]
    assert v[45]["results"]["diagram"]["hits"][0]["sources"] == [16, 107]
    assert not screen.diagram("有图 question_1-image_0", "题里给了CD和BC。")
    assert not screen.diagram("题面已给AE垂直于BC question_1-image_0", "AE垂直于BC。")
    assert not screen.diagram(
        "如图 question_1-image_0", "比如边长为1，我们先来试一试。"
    )
    assert screen.diagram("如图 question_1-image_0", "起点在左下角。")
    assert not screen.diagram("无占位符", "起点在左下角。")


def test_exact_affine_math(measurements):
    r, v, *_ = measurements
    assert r["outcomes"]["division"]["flag"]["tp_indices"] == [102]
    assert v[102]["results"]["division"]["hits"][0]["sources"] == [104, 125]
    assert v[64]["results"]["division"]["hits"][0]["sources"] == []
    assert v[123]["results"]["division"]["before_gate"] is False
    assert len([x for x in v[123]["division_checks"] if "×除数" in x["clause"]]) >= 2
    schema = division.schema("两数相除，商4余8，被除数、除数、商、余数四数之和等于415")
    assert schema == dict(q=4, r=8, d=79, scale=1)
    math = division.evaluate("5×除数+16=415；5×除数+20=415。", schema)
    assert [x["reject"] for x in math] == [True, False]
    assert division.schema("商店有2种糖") is None
    for expr in ("__import__('abc')", "2**8", "1//2", "(除数×除数)", "1÷0"):
        with pytest.raises(ValueError):
            division.solve(expr, division.values(dict(q=4, r=3, d=None, scale=10)))


def test_reproducible_run(tmp_path, measurements):
    offline.run(tmp_path, snapshot)
    lock = read(tmp_path / "offline_verified.json")
    assert lock["ok"] and lock["steps"] == 0 and lock["api"] == 0
    assert all(sha(tmp_path / f) == h for f, h in lock["files"].items())
    assert read(tmp_path / "summary.json") == measurements[0]
    assert len(rows(tmp_path / "mentions.jsonl")) == 149
    assert len(rows(tmp_path / "manifest.jsonl")) == 128
