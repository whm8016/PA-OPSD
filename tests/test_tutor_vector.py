import numpy as np

from scripts.experiments.study_cards.tutor_vector.encode import body, clean
from scripts.experiments.study_cards.tutor_vector.predict import (
    kernel,
    pick,
    solve,
    values,
)


def test_privacy():
    assert (
        body(
            "当前题\n[77]\n填空: 18个球 question_77-image_0\n时间: 2021-01-01\n结果: 错误"
        )
        == "填空:18个球插图"
    )
    assert clean("你解答了[42]和[43,44]。") == "你解答了和。"


def test_kernel():
    g = np.random.default_rng(42)
    x = [None, *[g.normal(size=(12, 3)) for _ in range(4)], np.arange(12) % 4]
    ix = np.arange(12)
    for flag in [True, False]:
        K = kernel(x, ix, ix, flag)
        assert np.allclose(K, K.T) and np.linalg.eigvalsh(K).min() > -1e-8
        y = g.normal(size=(12, 6))
        W = solve(K, y, 0.1)
        assert np.allclose(K @ W + 0.1 * W, y)


def test_vector_choices():
    u = np.eye(2)
    assert pick(values([u, u[::-1]], np.array([[0.0, 1.0], [0.0, 1.0]]))).tolist() == [
        1,
        0,
    ]
