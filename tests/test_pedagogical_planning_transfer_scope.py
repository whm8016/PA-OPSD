from datetime import datetime

import numpy as np

from scripts.experiments.pedagogical_planning.transfer_scope import (
    matched,
    paired_memory,
    remember,
)


def event(key, tags, ok=1):
    return {
        "qid": key,
        "tags": set(tags),
        "concepts": tags,
        "date": datetime.fromisoformat("2021-05-04T12:00:00"),
        "ok": ok,
        "result": "正确" if ok else "错误",
        "body": "填空:计算",
    }


def sample():
    return [
        event("1", ["A"]),
        event("2", ["B"]),
        event("1", ["A"]),
        event("4", ["A"], 0),
    ]


def test_related_day():
    r = remember.scope("2021年5月4日总共答对了多少道题？", sample())
    assert r["answer"] == "2" and r["positions"] == [1, 3]


def test_explicit_list():
    r = remember.scope("请给出记录[1]、[2]、[4]的题号及其结果。", sample())
    assert r["positions"] == [1, 2, 3, 4]
    assert r["answer"].endswith("[4]错误")


def test_never_invent():
    assert remember.scope("请给出记录[333]、[2]、[4]的题号及其结果。", sample()) is None


def test_missing_field():
    q = "题目[888]的文字是什么？"
    assert remember.flags(q, sample())[2] == 1
    assert remember.revise(q, sample(), "有", 0.90, 0.70)["answer"] == "Unknown"


def test_no_clock_truncation():
    r = remember.scope("2021年5月4日11:59:59共做了多少道题？", sample())
    assert r is None


def test_matched_class_balance():
    t = np.array([0, 1] * 32)
    fit = np.arange(len(t)) > 3
    removed = fit & (np.arange(len(t)) % 5 == 1)
    k = matched.reduce_rows(fit, removed, t, 42)
    assert not np.any(k & ~fit)
    assert np.array_equal(np.bincount(t[k]), np.bincount(t[fit & ~removed]))


def test_denominator_and_bounds():
    a = {
        "cluster": "a",
        "index": 1,
        "changed": True,
        "delta": 1,
        "missing": 1,
        "missing_base": True,
    }
    b = {"cluster": "b", "index": 1, "changed": False, "delta": 0, "missing": 0}
    r = paired_memory.result([a, b], 1)
    assert r["bounds"] == [0, 1] and r["rate"] == 0.5 and not r["strict_win"]


def test_loss_bounds():
    a = {
        "cluster": "a",
        "index": 1,
        "changed": True,
        "delta": -1,
        "missing": 1,
        "missing_new": True,
    }
    assert paired_memory.result([a], 1)["bounds"] == [-1, 0]
