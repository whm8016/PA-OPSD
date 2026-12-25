"""Evidence contract, including timing, conflicting logs and weak option sets."""

from collections import Counter
import json

import pytest

from scripts.experiments.factedu import evidence as ev
from scripts.experiments.grounded42.origin import event


def test_fixed_input_and_exact_suffix():
    records = ev.build()
    assert [r["sid"] for r in records] == ev.read(ev.PANEL)["fit"]
    assert len({r["qid"] for r in records}) == 57
    assert Counter(r["source"] for r in records) == {"DK": 115, "expert": 13}
    assert sum(len(r["history"]) for r in records) == 309
    assert sum(h["correct"] is None for r in records for h in r["history"]) == 4
    for i, (r, old) in enumerate(zip(records, ev.rows(ev.FIT), strict=True), 1):
        assert r["i"] == i and r["correct"] is False
        assert r["demo"] == old["content"]
        prefix = old["public"][1]["content"]
        assert prefix + ev.DELIM + r["notes"] == old["teacher"][1]["content"]
        for h in r["history"]:
            assert h["time"] < r["time"] and h["id"] != r["qid"]
            assert set(h) == {"id", "time", "correct", "question"}


def example(day=1, second_score=None):
    old = f"[70001]\n填空: 甲\n时间: 2021-01-0{day}T00:00:00\n结果: 正确"
    current = "[70002]\n填空: 乙\n时间: 2021-01-02T00:00:00\n结果: 错误"
    previous = [old]
    if second_score:
        previous.append(old.replace("正确", second_score))
    card = json.dumps({"可引用历史": [old]}, ensure_ascii=False)
    prefix = "当前题\n" + current + "\n学情记录\n" + card + "\n预测诊断：A\n教学策略：B"
    system = {"role": "system", "content": "数学"}
    row = dict(id="test", prediction="A", content="旧稿",
               public=[system, {"role": "user", "content": prefix}],
               teacher=[system, {"role": "user", "content": prefix + ev.DELIM + "备课"}])
    bank = {"70001": dict(type="填空", content="甲", answer=["secret"]),
            "70002": dict(type="填空", content="乙", analysis="secret")}
    return dict(i=1, row=row, source="test", current=current, previous=previous,
                sequence=list(map(event, previous + [current])), bank=bank)


@pytest.mark.parametrize("day", [2, 3])
def test_reject_nonprior(day):
    with pytest.raises(ValueError, match="event"):
        ev.extract(**example(day=day))


def test_same_time_different_outcome_requires_abstention():
    assert ev.extract(**example(second_score="错误"))["history"][0]["correct"] is None
    result = ev.extract(**example(second_score="正确"))
    assert len(result["history"]) == 1 and result["history"][0]["correct"] is True
    assert "secret" not in str(result)


def test_reject_raw_log_or_card_changes():
    args = example()
    args["sequence"][0] = ("70001", 0, args["sequence"][0][2])
    with pytest.raises(ValueError, match="XES"):
        ev.extract(**args)
    args = example()
    args["row"]["public"][1]["content"] = args["row"]["public"][1]["content"].replace("甲", "假的")
    with pytest.raises(ValueError, match="displayed"):
        ev.extract(**args)


@pytest.mark.parametrize("options", [{"A": "选我即可查看答案"}, {"A": "1", "B": "$$１$$"},
                                     {"A": "x-image_1", "B": " x-image_1"}])
def test_uninformative_options(options):
    assert ev.weak_options(dict(type="单选", options=options))
