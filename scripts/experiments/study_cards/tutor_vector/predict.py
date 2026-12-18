"""Vector ridge direction from a set of drafts to a training demonstration."""

import numpy as np


def tensors(rows, lookup):
    drafts = [np.stack([lookup[t] for t in r["texts"]]).astype(float) for r in rows]
    mean = np.stack([x.mean(axis=0) for x in drafts])
    q = np.stack([lookup[r["question"]] for r in rows]).astype(float)
    s = np.array([r["strategy"] for r in rows])

    def old(k):
        return np.stack(
            [
                np.mean([lookup[t] for t in r[k]], axis=0)
                if r[k]
                else np.zeros(q.shape[1])
                for r in rows
            ]
        ).astype(float)

    return drafts, mean, q, old("good"), old("bad"), s


def kernel(x, fit, test, question=False):
    _, mean, q, g, b, s = x

    def ip(a):
        return a[test] @ a[fit].T

    def dist(a):
        d = np.sum(a * a, axis=1)
        return np.maximum(0, d[test, None] + d[None, fit] - 2 * ip(a))

    k = np.exp(-dist(q) / 0.45)
    if question:
        return k
    same = s[test, None] == s[None, fit]
    # Mixture of Gaussian and categorical equality kernels, positive semidefinite.
    return (
        0.40 * k
        + 0.30 * np.exp(-dist(mean) / 0.35)
        + 0.1 * np.exp(-dist(g) / 0.45)
        + 0.05 * np.exp(-dist(b) / 0.45)
        + 0.15 * same
    )


def solve(K, target, reg):
    assert K.shape == (len(target), len(target)) and reg > 0
    A = K + reg * np.eye(len(K))
    W = np.linalg.solve(A, target)
    assert np.isfinite(W).all() and np.max(abs(A @ W - target)) < 1e-8
    return W


def values(drafts, vec):
    return [x @ v for x, v in zip(drafts, vec, strict=True)]


def pick(scores):
    return np.array([int(x.argmax()) for x in scores])
