import numpy as np

from scripts.experiments.study_cards.next_step.direction import generate
from scripts.experiments.study_cards.next_step.metrics import features
from scripts.experiments.study_cards.next_step.review import stat


def test_pairs():
    z = list(generate())
    assert len(z) == 256 and len({r["name"] for r in z}) == 16
    assert len({r["q"] for r in z}) == 128
    assert len({(r["a"], r["b"]) for r in z}) == 128
    for x, y in zip(z[::2], z[1::2], strict=True):
        assert x["q"] == y["q"] and x["text"] != y["text"]
        a, b = x["a"], x["b"]
        assert (a, b) == (y["a"], y["b"])
        u, v = x["result"], y["result"]
        assert u > v > 0
        if x["j"] < 8:
            assert a == (u + v) / 2 and b == (u - v) / 2
        else:
            assert a * a == u * v and u == b * b * v


def test_brackets():
    x = features(
        {"tokens": [10] * 192, "content": "[111] [121] [122] [123]"},
        "111",
        {"121"},
        {"122"},
    )
    assert x["wrong"] and x["external"] and not x["backed"] and x["cap"]
    assert x["refs"] == ["121", "122", "123"]
    y = features({"tokens": [0], "content": "[111]"}, "111", {"121"}, {"122"})
    assert y["absent"] and not y["wrong"] and not y["backed"]


def test_clusters_are_not_people():
    result = stat(np.array([1] * 20 + [-1] * 2), ["a"] * 20 + ["b"] * 2)
    assert result["mean"] > 0.8 and result["equal"] == 0 and result["p"] == 1.0
    assert result["wtl"] == [20, 0, 2] and result["clusters"] == 2
