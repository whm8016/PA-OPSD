"""Controlled plumbing tests. Never report fixture improvements as learner outcomes."""

import copy

import pytest
import torch

from scripts.experiments.opd_evolution_research.adaptive import (
    bridge,
    panel,
    policy,
    selective,
    value,
    worker,
)
from scripts.experiments.opd_evolution_research.adaptive import (
    induction as ind,
)
from scripts.experiments.opd_evolution_research.common import prompt


def row(i, mixed=True):
    text = (
        "当前题\n[123]\n测试\n知识点: 数学, 整数\n学情记录\n"
        + '{"可引用历史":[]}'
        + "\n预测诊断：测试"
    )
    msg = [dict(role="system", content="测试"), dict(role="user", content=text)]
    return dict(
        idx=i,
        q=str(i),
        id=str(i),
        cluster=str(i),
        tags=["history", "correct"] + (["mixed"] if mixed else []),
        topics=["整数"],
        public=msg,
        ids=prompt(msg),
    )


def candidate():
    return dict(
        uid="fixture",
        level="topic",
        topic="整数",
        trigger="history",
        exclude=[],
        action="先核对两题的数学关系",
        **{"except": "没有可用证据时从当前题入手"},
    )


def test_paired_cell_robustness():
    xs = [row(i, i < 4) for i in range(8)]
    risk = dict.fromkeys(range(8), False)
    g = {
        (a, i): dict.fromkeys(policy.KEYS, 3 if a != "E" else 4 if i < 4 else 2)
        for i in range(8)
        for a in "PEC"
    }
    c = candidate()
    stat = value.evaluate(xs, c, g, risk)
    assert stat["overall"]["weight"] == 0 and stat["positive"] == ["mixed"]
    bank = [(c, stat)]
    assert value.choose(xs[1], bank) == (0.5, c)
    assert value.choose(xs[5], bank) == (0, None)
    for mod in (dict(exclude=["mixed"]), dict(topic="乘法"), dict(trigger="none")):
        assert value.choose(xs[0], [(dict(c, **mod), stat)]) == (0, None)
    assert value.estimate(xs[:4], g, {})["weight"] == 0
    assert (
        value.estimate([dict(x, cluster="same") for x in xs[:4]], g, risk)["weight"]
        == 0
    )
    for i in (1, 2, 3):
        g["E", i] = g["P", i]
    assert value.estimate(xs[:4], g, risk)["reason"] == "weak_or_unstable"
    del g["C", 0]
    assert value.estimate(xs[:4], g, risk)["reason"] == "incomplete_grades"


def test_mixture_gradient_and_direction():
    torch.manual_seed(13)
    z, q, e = torch.randn(3, 5, 41).unbind(0)
    z = z.clone().requires_grad_(True)
    for w in (0.0, 0.25, 0.9, 1.0):
        m = worker.mixed_target(q, e, w)
        g = torch.autograd.grad(worker.v3.action_kl(z, m), z)[0]
        other = torch.autograd.grad(
            (1 - w) * worker.v3.action_kl(z, q) + w * worker.v3.action_kl(z, e), z
        )[0]
        expected = (z.softmax(-1) - (1 - w) * q.softmax(-1) - w * e.softmax(-1)) / len(
            z
        )
        torch.testing.assert_close(g, expected, atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(g, other)
    for bad in (-0.1, float("nan"), 1.1):
        with pytest.raises(ValueError):
            worker.mixed_target(q, e, bad)
    with pytest.raises(ValueError):
        worker.mixed_target(q, z, 0.35)


class Fake:
    def grade(self, text, gold):
        return dict.fromkeys(policy.KEYS, int(text[0])), "test", None

    def ask(self, system, material):
        if "previous" in material:
            if not system.startswith("题型级"):
                return {}
            c = candidate()
            for k in ("uid", "level"):
                del c[k]
            return dict(
                c,
                error="测试失误",
                evidence=[
                    dict(idx=x["idx"], quote=x["reply"]) for x in material["cases"]
                ],
            )
        if "candidate" in material:
            return dict(
                evidence=[
                    dict(idx=x["idx"], valid=True, reason="test")
                    for x in material["cases"]
                ],
                scope=dict(valid=True, reason="test"),
                privacy=dict(valid=True, reason="test"),
            )
        return dict(A=[], B=[], reason="fixture")


def test_scope_and_sources():
    cases = [dict(row(i), reply="需要完整引用的错误", family="数学") for i in range(4)]
    c = Fake().ask("题型级", dict(previous=[], cases=cases))
    assert ind.check(c, "topic", cases, []) is None
    assert ind.check(dict(c, topic=""), "strategy", cases, []) == "narrow_evidence"
    cases[2]["cluster"] = "1"
    assert ind.check(c, "topic", cases, []) == "duplicate_stem"
    bad = copy.deepcopy(c)
    bad["evidence"][0]["quote"] = "捏造的内容完全不符"
    assert ind.check(bad, "topic", cases, []) == "unverified_quote"
    assert ind.audit_reason(dict(evidence=[]), c, ()) == "audit_coverage"


def test_pilot_is_stable_and_no_unsupported_actions():
    xs = [row(i, i < 10) for i in range(12)]
    xs[2]["cluster"] = xs[0]["cluster"]
    c = candidate()
    plan = selective.schedule(xs, [c], pilot=True)
    assert selective.schedule(xs[::-1], [c], pilot=True) == plan
    assert plan[0]["cap"] == 16
    assert len({xs[i]["cluster"] for i in plan[0]["matched"]}) == 4
    assert not any(i >= 10 for i in plan[0]["matched"])
    assert value.task(xs[1], [])["prompts"] == {"P": policy.add(xs[1], None)}
    with pytest.raises(ValueError):
        value.task(xs[1], [], True)


def test_no_coverage_no_training(tmp_path):
    c = candidate()
    bank = [(c, dict(uid=c["uid"], strata={"mixed": dict(weight=0.5)}))]
    test = [dict(row(i), topics=[]) for i in range(10, 16)]

    def fail(*args):
        raise RuntimeError("no GPU should be used")

    event = selective.slow(
        tmp_path, [row(i) for i in range(4)], test, {}, bank, fail, None, {}, "s_"
    )
    assert (
        event["reason"] == "insufficient_confirmation_coverage" and not event["updates"]
    )


def test_actual_source_mining():
    if not (panel.RUN / "skills_20261219_a01/cases.json").exists():
        pytest.skip("optional data")
    xs = panel.read(panel.RUN / "skills_20261219_a01/cases.json")
    assert len(xs) == len({x["cluster"] for x in xs}) == 13
    for level, fn in [("strategy", ind.time_conflicts), ("principle", ind.overclaims)]:
        c = fn(xs)
        assert not ind.check(c, level, xs, [])
        refs = {x["idx"]: x for x in xs}
        assert all(e["quote"] in refs[e["idx"]]["reply"] for e in c["evidence"])


@pytest.mark.parametrize("mode", ["gain", "reject", "rollback"])
def test_end_to_end(tmp_path, mode):
    panels = {}
    refs = {}
    seen = {}
    for r in (1, 2):
        for j, role in enumerate(("source", "gate", "learn", "confirm")):
            ids = [100 * r + j * 10 + i for i in range(4)]
            panels[f"r{r}_{role}"] = [row(i) for i in ids]
            refs.update(dict.fromkeys(ids, "ref"))

    def fake_gpu(name, tasks, jobs, step="forward"):
        seen[name] = jobs
        if step != "forward":
            d = tmp_path / name
            d.mkdir()
            p = bridge.package(d, tasks, jobs, step)
            assert panel.read(p / "bind.json")["planned_updates"] == 3
            assert all(x["mix"] == dict(E=0.5, C=0.5, U=1) for x in tasks)
            return {}, {k: dict(weights=name + k) for k in jobs}
        if name.endswith("confirm"):
            assert all(v["read"] == "P" for k, v in jobs.items() if k != "B")
        return {
            (a, x["idx"]): (
                "3"
                if a == "E"
                and mode != "reject"
                and (not name.endswith("confirm") or mode == "gain")
                else "2"
            )
            + " 自动化测试示范文本"
            for x in tasks
            for a in jobs
        }, {}

    result = selective.cycles(tmp_path, panels, refs, fake_gpu, Fake())
    # Repeated identical proposals in round two are declined before a second update.
    assert result["trained"] == int(mode != "reject")
    assert result["accepted"] == int(mode == "gain")
    assert seen["r2_source"]["P"]["from"] == result["incumbent"]
    assert (result["incumbent"] == bridge.origin()) == (mode != "gain")
