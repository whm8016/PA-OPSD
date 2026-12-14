import importlib
from pathlib import Path

import pytest


@pytest.fixture()
def api(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "scripts/experiments/skill_evolution")
    )
    return importlib.import_module("cases"), importlib.import_module("program")


def family(c):
    return list(
        c.cases(
            {
                "uid": "x",
                "k": "32",
                "h": [10000, "32", 1],
                "d": [[i * 1000, str(i), i % 2] for i in range(6)],
                "t": 12000,
                "stem": "一题",
                "order": [1, 2, 5, 0, 4, 3],
            }
        )
    )


def test_intervention(api):
    c, p = api
    xs = family(c)
    assert [x["g"] for x in xs] == [0, 1, 2, 0, 1, 0]
    assert xs[0]["history"] == xs[-1]["history"][::-1]
    for x in xs:
        assert c.chat(x) == c.chat(dict(x, g=-1))
        assert p.execute(x, [True, "latest", 2])[0] == x["g"]


def test_source_only(api):
    c, p = api
    xs = family(c)
    result = p.induce(xs, [0] * len(xs))
    assert result["value"] == 3
    assert result["program"][0] and result["program"][2] == 2
    for x in xs:
        assert p.compact(x, "compact", result) == p.compact(
            dict(x, g=-1), "compact", result
        )
    assert p.induce(xs, [x["g"] for x in xs])["value"] == 0
