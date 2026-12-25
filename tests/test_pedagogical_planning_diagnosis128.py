import numpy as np
import json
from scripts.experiments.pedagogical_planning.diagnosis128.probe import with_reason
from scripts.experiments.pedagogical_planning.diagnosis128.paired import stats
from scripts.experiments.pedagogical_planning.structure128.score import metric
from scripts.experiments.pedagogical_planning.structure128.build import LABELS
from scripts.experiments.pedagogical_planning.diagnosis128.probe import (
    compact,
    number,
    evidence,
    teacher,
)
from scripts.experiments.pedagogical_planning.diagnosis128.state import visible
from scripts.experiments.pedagogical_planning.diagnosis128.facts import inspect


def test_missing_stays_in_label_union():
    g = LABELS + [LABELS[2]]
    p = LABELS + [""]
    d = stats(g, p, np.array([[1.0] * 5, [1.0] * 4 + [0.0]]))
    assert np.isclose(d["macro"][0], (3 + 2 / 3) / 5)
    assert np.isclose(d["four"][0], (3 + 2 / 3) / 4)
    assert d["macro"][1] == 1
    assert d["acc"][0] == 0.8


def test_intervention_prefix_is_cut_before_target():
    v = compact([{"answer": 'A"B'}] * 3)
    reason = "答对1/2，距上次答对3天。"
    out = with_reason(v, reason)
    assert out.endswith('"diagnosis": "') and not any(l in out for l in LABELS)
    assert json.loads(out + 'x"}') == dict(
        memory=[dict(id=f"Q{i}", answer='A"B') for i in [1, 2, 3]],
        reason=reason,
        diagnosis="x",
    )


def test_question_bootstrap_matches_repeated_rows():
    g = LABELS + [LABELS[2]]
    p = [LABELS[2]] * 3 + [LABELS[3], ""]
    weights = np.array([[2, 2, 0, 3, 1], [3, 0, 1, 1, 0], [0, 0, 0, 0, 1]])
    m = stats(g, p, weights)
    for i, w in enumerate(weights):
        literal = metric(np.repeat(g, w).tolist(), np.repeat(p, w).tolist())
        assert np.isclose(m["macro"][i], literal["official_set_f1"])
        assert np.isclose(m["four"][i], literal["fixed_four"])
        assert np.isclose(m["acc"][i], literal["correct"] / sum(w))


def test_ties_cannot_override_last_success_or_certify_transfer():
    old = dict(q="A", tags=["geometry"], time="2021-01-01T15:00:00", ok=1, body="A")
    cur = dict(old, q="B", time="2021-01-08T12:00:00", ok=0)
    tied = dict(old, q="X", time=cur["time"], body="SECRET")
    h = [dict(old, tags=["misc"])] * 197 + [old, tied, cur]
    assert visible(h)["any_tag"] == dict(n=1, correct=1, days=6, latest=["A"])
    assert "6个完整日" in number(h) and "SECRET" not in evidence(h)
    assert teacher(h, "k", {"k": dict(current="B", eligible=["X"], steps=[])}, {}) == ""


def test_memory_prefix_projects_only_answers():
    s = compact([dict(answer="Unknown", diagnosis="SECRET", query="SECRET")] * 3)
    assert (
        "SECRET" not in s and s.endswith('"diagnosis": "') and s.count("Unknown") == 3
    )


def test_facts_do_not_credit_a_correct_label_or_tied_success():
    old = dict(q="10", tags=["T"], time="2021-01-01T15:00:00", ok=1, body="x")
    cur = dict(old, q="11", time="2021-01-08T12:00:00", ok=0)
    h = [old] * 198 + [dict(cur, q="12", ok=1), cur]
    reason = "此前至少一个知识标签相同的题答对198/198，距上次答对6天。曾答对[12]"
    check = inspect(h, reason, '{"reason":"...","diagnosis":"..."}')
    assert check["reason_first"] and check["both"] and check["bad_cites"]
    check = inspect(h, reason.replace("6天", "7天"), '{"diagnosis":"","reason":""}')
    assert not check["reason_first"] and not check["both"]
