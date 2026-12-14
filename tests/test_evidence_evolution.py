from types import SimpleNamespace

import numpy as np

from scripts.experiments.evidence_evolution.branch import K, Policy
from scripts.experiments.evidence_evolution.score import influence


def fixture():
    rng = np.random.default_rng(317)
    p = rng.uniform(0.1, 0.95, (80, 32))
    return SimpleNamespace(
        p=p, rows=np.arange(len(p)), values=(rng.random(p.shape) < p).astype(int)
    )


def test_branch_exhaustive_and_sealed():
    p = fixture()
    z = p.values - p.p
    policy = Policy(p)
    r, j = policy.target(z, "branch")
    masked = np.full_like(z, np.nan)
    masked[p.rows[:, None], j] = z[p.rows[:, None], j]
    assert np.array_equal(policy.walk(masked, K)[0], j)
    for col in range(32):
        xx = z.copy()
        xx[:, col] = np.nan
        expected = policy.walk(xx, K, np.full(len(z), col))[1]
        np.testing.assert_allclose(r[:, col], expected, atol=1e-12)
        xx[:, col] = 1 - p.values[:, col] - p.p[:, col]
        np.testing.assert_array_equal(policy.target(xx, "branch")[0][:, col], r[:, col])


def test_indirect_effect():
    p = fixture()
    z = p.values - p.p
    a = Policy(p)
    target, j = a.target(z, "delete")
    for step in (0, 3):
        key = p.rows, j[:, step]
        x = z.copy()
        x[key] += 1 - 2 * p.values[key]
        delta = abs(target[key] - a.target(x, "delete")[0][key])
        assert np.any(delta > 1e-10) == (step == 0)


def test_auc():
    p = SimpleNamespace(
        task=np.array([0, 0, 0, 1, 1, 2]), label=np.array([0, 1, 1, 0, 1, 1])
    )
    a, b, inf = influence(p, np.array([0.3, 0.3, 0.4, 0.2, 0.1, 0.4]))
    assert a == 0.5 and b == 0.375
    assert np.isclose(inf.sum(), 0)


def test_sampled_branch_has_correct_expectation():
    from scripts.experiments.evidence_evolution.one_path import one

    p = fixture()
    z = p.values - p.p
    policy = Policy(p)
    exact, j = policy.target(z, "branch")
    probs = np.array([0.1, 0.3, 0.2, 0.4])
    estimates = {}
    for seed in range(256):
        a, cuts, _ = one(policy, z, 4, seed, probs=probs)
        for row, cut in enumerate(cuts):
            estimates[row, cut] = a[row]
        if len(estimates) == len(z) * 4:
            break
    for row in range(len(j)):
        mean = sum(prob * estimates[row, i] for i, prob in enumerate(probs))
        np.testing.assert_allclose(mean, exact[row], atol=1e-12)
