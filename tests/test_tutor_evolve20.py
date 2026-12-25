"""No GPU, network, development, or sealed examples."""

import math
from copy import deepcopy
from types import SimpleNamespace
import pytest
from scripts.experiments.tutor_evolve20 import lesson, probe, audit


@pytest.fixture(scope="module")
def campaign():
    data = lesson.material()
    pool = lesson.sources(data)
    return data, pool, *lesson.panel(data, pool)


def test_material(campaign):
    data, pool, cases, fit, tasks = campaign
    assert [x["i"] for x in pool] == [4, 11, 24, 35, 37, 79, 89]
    assert sum(len(x["items"]) for x in tasks) == 309
    assert sum(len(set(x["truth"].values())) == 2 for x in cases) == 93
    assert len({x["id"] for x in fit}) == 128
    assert len({x["cluster"] for x in data}) == 53
    assert min(len(x["sources"]) for x in cases) >= 3
    assert all(data[x["i"]]["code"] == "V" for x in pool)


def test_veto(campaign):
    data, pool, cases, _, _ = campaign
    for x, c in zip(data, cases, strict=True):
        group = [w for w in pool if w["i"] in c["sources"]]
        assert all(lesson.exclude(x, w) == [] for w in group)
        for axis in ("id", "cluster", "template", "old"):
            assert len({w[axis] for w in group}) == len(group)
        assert {w["kind"] for w in group} == {"outcome", "praise"}
    w = pool[0]
    x = data[4]
    assert set(lesson.exclude(x, w)) >= {
        "person",
        "question",
        "shared_item",
        "same_words",
    }
    assert "same_words" in lesson.exclude(
        {**x, "draft": "刚才那道题[456]你做得非常棒！"}, w
    )
    assert "person" in lesson.exclude(
        {**x, "id": x["id"].split("||")[0] + "||other"}, w
    )
    assert not lesson.fold(data[0], pool[:2])["active"]
    assert "question" in lesson.exclude(
        next(x for x in data if x["qid"] == "2198"), pool[1]
    )
    assert (
        lesson.messages(data[0]["public"], data[0]["joint"], False)["lesson"]
        == data[0]["joint"]
    )


def test_rollout_never_in_prompt(campaign):
    data, pool, cases, fit, tasks = campaign
    assert all("答" + k not in lesson.LESSON for k in "对错过")
    changed = [dict(x, online="UNSEEN_XX", draft="HIDDEN_X") for x in data]
    _, _, new_tasks = lesson.panel(changed, pool)
    assert new_tasks == tasks
    assert lesson.sources([dict(x, code="X") for x in data]) == []
    assert lesson.sources([dict(x, online="UNSEEN_XX") for x in data]) == pool
    for c, g, t in zip(cases, fit, tasks, strict=True):
        assert set(g) == {"id", "chats"} and set(t) == {"id", "prompts", "items"}
        assert (
            c["lengths"]["lesson"]
            == c["lengths"]["generic"]
            == c["lengths"]["joint"] + 38
        )
        assert all("truth" not in z and "right" not in z for z in t["items"])


def test_audit_token_alignment(campaign):
    _, _, cases, fit, tasks = campaign
    tr = SimpleNamespace(op=SimpleNamespace(ids=lambda tok, c: lesson.prompt(c)))
    tok = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: lesson.encode(text)
    )
    for a, b in zip(fit, tasks, strict=True):
        probe.validate(tok, tr, a, b)
    bad = deepcopy(tasks[0])
    bad["items"][0]["prefix"][-1] = 0
    with pytest.raises(AssertionError):
        probe.validate(tok, tr, fit[0], bad)
    with pytest.raises(AssertionError):
        lesson.card(
            fit[0]["chats"]["public"][1]["content"].replace("2021-05-05", "2030-01-01")
        )
    assert [len(lesson.encode(s)) for s in ("答对", "答错", "答过", "做过")] == [
        2,
        2,
        2,
        1,
    ]


def test_person_metric_balance(campaign):
    _, _, cases, _, tasks = campaign
    raw = []
    for c, t in zip(cases[:4], tasks[:4], strict=True):
        for k in t["items"]:
            row = dict(
                i=c["i"],
                id=c["id"],
                old=k["old"],
                prefix=k["prefix"],
                options=k["options"],
                values={},
            )
            for arm, p in t["prompts"].items():
                z = (
                    [3.0, 2.0, 1.0]
                    if arm != "lesson" or c["truth"][k["old"]] == "正确"
                    else [2.0, 3.0, 1.0]
                )
                row["values"][arm] = dict(
                    raw=z,
                    log_z=4.0,
                    top_raw=[3.0, 2.0, 1.0, 0.5, 0.2],
                    top=[k["options"][z.index(y)] for y in [3.0, 2.0, 1.0]] + [2, 3],
                    last_input=len(p) + len(k["prefix"]) - 1,
                )
            raw.append(row)
    rep, people, detail = audit.evaluate(cases[:4], tasks[:4], raw)
    assert rep["n"] == 4 and len(detail) == 7
    assert rep["primary"]["delta"] == pytest.approx(math.exp(-1) - math.exp(-2))
    assert rep["groups"]["both"]["arms"]["generic"]["balanced"]["signed"] == 0
    assert people[2]["generic"]["all"]["signed"] < 0
    assert rep["primary"]["wins"] == 2 and rep["primary"]["losses"] == 0
    raw[0]["values"]["generic"]["last_input"] += 1
    with pytest.raises(AssertionError):
        audit.evaluate(cases[:4], tasks[:4], raw)


def test_all_probability_mass():
    x = dict(
        raw=[2, 1, 0],
        log_z=3.0,
        top_raw=[2.0, 1.0, 0.0, -0.5, -0.6],
        top=lesson.IDS3 + [2, 3],
        last_input=9,
    )
    a = audit.metric(x, True, 9)
    b = audit.metric(x, False, 9)
    assert a["p_true"] == b["p_false"]
    assert a["signed"] == -b["signed"]
    assert a["p_other"] > 0 and a["p_neutral"] > 0
    with pytest.raises(AssertionError):
        audit.metric(dict(x, log_z=2.0), True, 9)
