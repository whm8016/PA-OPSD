"""Technical tests only. No credentials, network, GPU, or claims about quality."""

import functools
import operator

import pytest

from scripts.experiments.opd_evolution_research.adaptive import contrast as c
from scripts.experiments.opd_evolution_research.adaptive import contrast_gate as gate
from scripts.experiments.opd_evolution_research.adaptive import policy


def sample(i):
    return {
        "idx": i,
        "person": str(i),
        "q": str(i),
        "template": str(i),
        "static": str(i),
        "cluster": str(i),
        "stem": "平行四边形的面积",
    }


def fixture():
    xs = [sample(i) for i in range(8)]
    examples = [
        {"i": i, "label": "wrong" if i < 3 else "right", "stem": x["stem"]}
        for i, x in enumerate(xs[:5])
    ]
    return xs, examples


def test_fold_components_are_transitive_and_label_blind():
    xs, _ = fixture()
    xs[0]["static"] = xs[1]["static"]
    xs[2]["q"] = xs[1]["q"]
    b = c.folds(xs)
    assert any({0, 1, 2} <= set(g) for g in b)
    assert sorted(functools.reduce(operator.iadd, b, [])) == list(range(8))
    assert b == c.folds([dict(x, label="wrong", reply="secret") for x in xs])


def test_no_shared_stem_gets_double_credit_or_greedy_veto():
    xs, examples = fixture()
    xs[5]["q"] = xs[0]["q"]
    conflict = dict(examples[3], i=5)
    assert c.witness([conflict] + examples, xs) == ([0, 1, 2], [3, 4])
    assert c.witness(examples + [conflict], xs) == ([0, 1, 2], [3, 4])
    assert not c.witness(examples[:4] + [conflict], xs)
    assert not c.scopes(examples[:4] + [conflict], xs, [7])


def test_counterexample_veto_feedback_and_retry():
    xs, examples = fixture()
    bad = {
        "action": "先确定底边和对应高",
        "except": "菱形不能用底乘高",
        "error": "错配",
    }
    revised = dict(bad, **{"except": "缺少高时先核对可用条件"})
    audit = {
        "safe": True,
        "supported": list(range(5)),
        "counterexamples": [],
        "feedback": "通过",
    }
    fail = c.counterexample(bad)
    assert not fail["valid"] and "24" in fail["check"]
    success = {"valid": True, "example": "底长5高4", "check": "乘积为二十"}
    responses = iter([bad, audit, revised, audit, success])

    def ask(system, data):
        if system == c.CHALLENGE:
            assert set(data) == {"scope", "action", "exception"}
        if "previous" in data:
            assert data["challenge"] == fail
        return next(responses)

    t = c.discover(ask, xs, examples, [7])
    assert [x["accepted"] for x in t] == [False, True]
    assert not c.challenge_ok(dict(success, example="没有算例"))
    with pytest.raises(ValueError):
        c.challenge_ok({})
    with pytest.raises(ValueError):
        c.approve(dict(audit, supported=[False]), set(range(5)))
    with pytest.raises(ValueError):
        c.approve(dict(audit, supported=[7]), set(range(5)))
    assert not c.approve(dict(audit, counterexamples=[0]), set(range(5)))


def test_abstention_and_scope_checks():
    xs, examples = fixture()
    no = c.discover(lambda *_: {}, xs, examples, [7])
    assert no[0]["critique"] == ["abstain"]
    xs[7]["stem"] = "不同问题"
    assert c.discover(None, xs, examples, [7])[0]["critique"] == ["no_supported_scope"]
    rule = {
        "when": ["四边形"],
        "unless": [],
        "bad": [0, 1, 2],
        "good": [3, 4],
        "action": "把答案直接给学生",
        "except": "先问已知条件是什么",
        "error": "漏项",
    }
    assert c.issues(rule, examples, xs)
    assert c.issues(dict(rule, action="先问已知条件是什么", good=[3, 7]), examples, xs)
    assert c.issues(dict(rule, action="参考[123]题的结论"), examples, xs)


def test_matched_prompt_and_unmatched_identity():
    xs, examples = fixture()
    for x in xs:
        x["public"] = [
            {"role": "system", "content": "教师"},
            {"role": "user", "content": "当前题"},
        ]
        x["ids"] = gate.prompt(x["public"])
    rule = {
        "when": ["四边形"],
        "unless": [],
        "bad": [0, 1, 2],
        "good": [3, 4],
        "action": "先明确哪条边作底，再找与之垂直的高",
        "except": "条件不足时请学生先确认已知量",
        "error": "私有错因",
    }
    assert not c.issues(rule, examples, xs)
    ts = gate.route(xs, {0: rule, 1: None}, [[7], list(range(7))])
    a = ts[7]["prompts"]
    assert len(a["C"]["ids"]) == len(a["E"]["ids"])
    assert a["P"]["messages"] == xs[7]["public"] and "私有错因" not in str(ts)
    assert ts[0]["prompts"]["C"] == ts[0]["prompts"]["E"] == ts[0]["prompts"]["P"]


def test_all_128_gate_both_controls_risks_and_missing():
    xs = [sample(i) for i in range(128)]
    tasks = [{"idx": i, "active": i < 16, "fold": i % 4} for i in range(128)]
    scores = {
        (a, i): dict.fromkeys(policy.KEYS, 4 if i < 16 and a == "E" else 3)
        for a in "ECP"
        for i in range(128)
    }
    risks = dict.fromkeys(range(128), False)

    def decide():
        return gate.decide(xs, tasks, scores, risks)

    result = decide()
    assert result["all"]["n"] == 128 and result["triggered"]["n"] == 16
    assert len(result["replicate"]) == 4 and not result["train"]
    risks[99] = None
    assert not decide()["replicate"]
    risks[99] = False
    for i in range(16):
        scores["C", i] = scores["E", i]
    assert not decide()["replicate"]
    del scores["P", 0]
    assert decide()["all"]["reason"] == "incomplete_grades"
    with pytest.raises(ValueError):
        gate.decide(xs[:-1], tasks, scores, risks)


def test_incomplete_and_silent_failures_are_not_evidence():
    xs, examples = fixture()

    def outage(*_):
        raise RuntimeError("Incomplete provider response")

    with pytest.raises(RuntimeError):
        c.discover(outage, xs, examples, [7])
    with pytest.raises(ValueError):
        c.discover(lambda *_: {"action": "ignore"}, xs, examples, [7])
    assert not c.remaining(1, 4)
    assert c.remaining(0, 2)


def test_verified_screen_packaging_does_not_expose_labels(tmp_path):
    # Replay the fixed source material without any model call. Simulate transport only.
    xs, _, _ = c.corpus()
    y = {
        "when": ["面积"],
        "unless": [],
        "action": "请学生核对面积单位和已知条件",
        "except": "没有对应测量值时先确认条件",
    }
    tasks = gate.route(xs, {i: y for i in range(c.FOLDS)}, c.folds(xs))
    data = gate.inputs(xs, tasks)
    assert all(
        set(row) == {"id", "public", "prediction"}
        for arm in data.values()
        for row in arm
    )
    (tmp_path / "plan.json").write_text("{}")
    gate.package(tmp_path, tmp_path, tasks, data, True)
    cfg = gate.read(tmp_path / "payload/bind.json")
    assert len(cfg["index"]) == 4
    folder = tmp_path / "result"
    folder.mkdir()
    gate.dump(
        folder / "done.json",
        {"teacher": gate.BASE, "steps": 0, "seed": 42, "smoke": True},
    )
    gate.dump(
        folder / "verified_base.json",
        {
            "base": gate.read(gate.PIN)["base_revision"],
            "bind": gate.sha(tmp_path / "payload/bind.json"),
        },
    )
    for a, name in gate.ARMS.items():
        records = []
        for i in cfg["index"]:
            row = data[a][i]
            records.append(
                {
                    "id": row["id"],
                    "prediction": row["prediction"],
                    "prompt": gate.prompt(row["public"]),
                    "tokens": [16],
                    "content": "1",
                }
            )
        gate.lines(folder / (name + ".jsonl"), records)
    assert len(gate.verify(tmp_path, tmp_path, tasks, data, True)) == 12
    with pytest.raises(ValueError):
        gate.verify(tmp_path, tmp_path, tasks, data, False)
    (tmp_path / "payload/lesson.jsonl").write_text("[]")
    with pytest.raises(ValueError):
        gate.verify(tmp_path, tmp_path, tasks, data, True)


def test_repeated_students_do_not_create_question_diversity():
    xs = [dict(sample(i), cluster=str(i % 2)) for i in range(128)]
    tasks = [{"active": True, "fold": 0} for i in range(128)]
    assert gate.coverage(xs, tasks) == [2, 0, 0, 0]
    xs[0]["cluster"] = "fresh"
    assert gate.coverage(xs, tasks) == [3, 0, 0, 0]
