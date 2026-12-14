import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture()
def sel(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[1] / "scripts/experiments/skill_evolution")
    )
    return importlib.import_module("selection_margin")


def test_cycle_beyond_pairs(sel):
    z = np.array([[[0, 2, -4], [-4, 0, 2], [2, -4, 0]]])
    m2, m3 = sel.margins(z, np.array([[0, 1, 2]]))
    assert m2[0] == 1 and m3[0] == -2
    with pytest.raises(ValueError):
        sel.margins(z, np.array([[0, 1, 1]]))


def test_offset_and_order(sel):
    rng = np.random.default_rng(413)
    z = rng.normal(size=(20, 6, 3))
    y = np.tile([0, 1, 2, 0, 1, 2], (20, 1))
    base = sel.priority(z, y)
    shifted = sel.priority(z + [6, -5, 2] + rng.normal(size=(20, 6, 1)), y)
    assert not np.allclose(base["hard"], shifted["hard"])
    for key in ("center", "pair", "cycle"):
        np.testing.assert_allclose(base[key], shifted[key], atol=1e-12)
        np.testing.assert_allclose(
            base[key], sel.priority(z[:, ::-1, ::-1], 2 - y[:, ::-1])[key]
        )


def test_against_linear_program(sel):
    optimize = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(20261213)
    z = rng.normal(size=(100, 6, 3))
    y = np.tile([0, 1, 2, 0, 1, 2], (100, 1))
    z[50:] += 7 * np.eye(3)[y[50:]]
    expected = []
    for x, t in zip(z, y, strict=True):
        # b_other - b_gold + m <= logit_gold - logit_other
        rows = [
            (np.eye(3)[j] - np.eye(3)[a], v[a] - v[j])
            for v, a in zip(x, t, strict=True)
            for j in range(3)
            if a != j
        ]
        result = optimize.linprog(
            [0, 0, 0, -1],
            A_ub=[[*d, 1] for d, _ in rows],
            b_ub=[b for _, b in rows],
            bounds=[(0, 0)] + [(None, None)] * 3,
        )
        assert result.success
        # Both linprog's minimized objective and the priority are -m.
        expected.append(result.fun)
    assert min(expected) < 0 < max(expected)
    np.testing.assert_allclose(sel.priority(z, y)["cycle"], expected, atol=1e-9)


def test_paired_inputs(sel):
    row = {
        "uid": "u",
        "k": "9",
        "stem": "测试",
        "h": [8000, "9", 1],
        "d": [[i * 1000, str(i), i % 2] for i in range(6)],
        "t": 9000,
        "order": [3, 5, 0, 1, 4, 2],
    }
    u, v = sel.panels(row)
    for x, y in zip(u, v, strict=True):
        assert x["g"] == y["g"] and x["history"] != y["history"]
        assert sorted(x["history"]) == sorted(y["history"])
    row["d"][1][0] = 8000
    with pytest.raises((AssertionError, ValueError)):
        sel.panels(row)
