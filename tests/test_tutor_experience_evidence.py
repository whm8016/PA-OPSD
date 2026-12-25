import json

import pytest

from scripts.experiments.opd_evolution_research import history_audit as hist
from scripts.experiments.opd_evolution_research import pattern_candidates as miner
from scripts.experiments.opd_evolution_research.adaptive import (
    induction,
    mine,
    panel,
    review,
)


def test_missing_review_fails_closed(monkeypatch):
    def fail(*args):
        raise RuntimeError("Incomplete provider response stub")

    monkeypatch.setattr(review.Reviewer, "ask", fail)
    obj = object.__new__(mine.Scoped)
    assert obj.ask("check", {"candidate": {}}) == {"missing": "RuntimeError"}
    with pytest.raises(RuntimeError):
        obj.ask("generate", {"previous": []})


def test_generation_fallback_full_reviews(tmp_path):
    source = panel.RUN / "skills_20261219_a01/cases.json"
    if not source.exists():
        pytest.skip("optional data")

    class Fixture:
        def ask(self, system, material):
            if "previous" in material:
                raise RuntimeError("Incomplete provider response stub")
            if not material["candidate"]["topic"]:
                return {"missing": "fixture"}
            return dict(
                evidence=[
                    dict(idx=x["idx"], valid=True, reason="fixture")
                    for x in material["cases"]
                ],
                scope=dict(valid=True, reason="fixture"),
                privacy=dict(valid=True, reason="fixture"),
            )

    result = induction.induce(Fixture(), tmp_path, panel.read(source))
    assert len(result["eligible"]) == 1
    assert all(x["source"] == "pattern" for x in result["report"])
    assert result["report"][1]["action_review"] == "not_run"


def example():
    past = [
        "[71]\n题目\n时间: 2021-01-01T12:30:00\n结果: 错误",
        "[72]\n题目\n时间: 2021-01-03T11:15:00\n结果: 正确",
    ]
    card = json.dumps({"可引用历史": past}, ensure_ascii=False)
    return dict(
        idx=5,
        q="70",
        public=[
            {},
            {
                "content": "当前题\n[70]\n时间: 2021-01-03T12:30:00\n学情记录\n"
                + card
                + "\n预测诊断：未知"
            },
        ],
    )


def test_public_boundary():
    x = example()
    assert not hist.claims(x, "刚才你在[72]题做得很好。题目[70]。")
    assert hist.claims(x, "刚才你在做[71]题时")[0]["seconds"] == 172800
    assert hist.claims(x, "之前做对的[71]")[0]["kind"] == "wrong_as_correct"
    assert hist.claims(x, "你做过[777]")[0]["kind"] == "unlisted"
    assert not hist.claims(x, "之前[71]与[72]的一步")
    x["public"][1]["content"] = x["public"][1]["content"].replace(
        "2021-01-01", "2021-01-04"
    )
    with pytest.raises(ValueError):
        hist.claims(x, "刚才你在[71]题")


def test_missing_and_disagreement():
    x = example()
    answers = {("P", 5): "做过[71]", ("E", 5): "刚才你在[71]题"}
    assert hist.compare([x], answers, {5: False})[0][5] is True
    answers["E", 5] = "上次的[71]题"
    assert hist.compare([x], answers, {})[0][5] is None
    assert hist.compare([x], answers, {5: True})[0][5] is True


def test_mining_without_network():
    source = panel.RUN / "skills_20261219_a01/cases.json"
    if not source.exists():
        pytest.skip("optional local locked data")
    rows = panel.read(source)
    candidates = miner.proposals(rows)
    assert list(candidates) == list(induction.LEVELS)
    assert not miner.proposals(rows[:2])
    for k, c in candidates.items():
        assert induction.check(c, k, rows, []) is None
        assert all(str(e["idx"]) not in c["action"] for e in c["evidence"])
