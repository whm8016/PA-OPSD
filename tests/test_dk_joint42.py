from copy import deepcopy

import pytest

from scripts.experiments.dk_joint42 import (
    OLD,
    PIN,
    SRC,
    START,
    TEACHER,
    R,
    load,
    read,
    rows,
    sha,
)
from scripts.experiments.dk_joint42.prepare import baseline, match


def test_no_other_change():
    a, d = load()
    b = match(a, rows(OLD / "demo.jsonl"), rows(R / "sources.jsonl"))
    assert b == rows(R / "b.jsonl")
    assert len(a) == len(b) == 128 and len(d) == 140
    assert all(
        {k for k in x if x[k] != y[k]} <= {"content"} for x, y in zip(a, b, strict=True)
    )
    assert sum(x != y for x, y in zip(a, b, strict=True)) == 115
    assert all("teacher" not in x and "content" not in x for x in d)
    assert START != TEACHER
    for f, h in PIN.items():
        assert sha(f) == h
    assert read(R / "plan.json")["gpu"] == sha(SRC / "gpu.py")


def test_swap_mismatch_fails():
    a, _ = load()
    demo = rows(OLD / "demo.jsonl")
    src = rows(R / "sources.jsonl")
    for bad in [demo[::-1], demo[:-1]]:
        with pytest.raises((AssertionError, ValueError)):
            match(a, bad, src)
    bad = deepcopy(demo)
    bad[0]["public"][1]["content"] += "答案"
    with pytest.raises(AssertionError):
        match(a, bad, src)
    bad = deepcopy(demo)
    i = next(i for i, s in enumerate(src) if not s["used"])
    bad[i]["content"] = src[i]["text"]
    with pytest.raises(AssertionError):
        match(a, bad, src)


def test_reference():
    _, d = load()
    assert baseline(d) == rows(R / "baseline.jsonl")
    with pytest.raises(AssertionError):
        baseline(d[::-1])
