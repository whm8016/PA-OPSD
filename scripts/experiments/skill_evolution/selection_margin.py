"""Offline selector for matched sets of three-action counterfactuals."""

from itertools import product

import numpy as np


def margins(logits, targets):
    """Return worst two-cycle and three-cycle mean weights for each candidate."""
    z, y = np.asarray(logits, dtype=float), np.asarray(targets)
    if z.ndim != 3 or z.shape[-1] != 3 or y.shape != z.shape[:2]:
        raise ValueError("Expected [sets, views, 3] and [sets, views]")
    if not np.isfinite(z).all() or not np.isin(y, [0, 1, 2]).all():
        raise ValueError("Invalid logits or actions")
    if not all((y == a).any(1).all() for a in range(3)):
        raise ValueError("Each candidate must include all actions")
    edges = np.stack(
        [
            np.where((y == a)[..., None], z[..., a, None] - z, np.inf).min(1)
            for a in range(3)
        ],
        axis=1,
    )
    a, b, c = (edges[:, i] for i in range(3))
    two = (
        np.minimum.reduce([a[:, 1] + b[:, 0], a[:, 2] + c[:, 0], b[:, 2] + c[:, 1]]) / 2
    )
    three = np.minimum(a[:, 1] + b[:, 2] + c[:, 0], a[:, 2] + c[:, 1] + b[:, 0]) / 3
    return two, three


def choices(middle):
    """Hold slot 2 fixed externally. The two other slots have matched labels."""
    return np.array(
        [
            [6 * i, 6 * i + 1, 6 * middle + 2, 6 * middle + 3, 6 * j + 4, 6 * j + 5]
            for i, j in product(range(2), repeat=2)
        ]
    )


def scores(logits, targets, middle):
    """Replay the old overlapping candidate sets."""
    ids = choices(middle)
    return priority(np.asarray(logits)[ids], np.asarray(targets)[ids])


def priority(logits, targets):
    """Larger score means higher priority. Ties resolved externally."""
    z, y = np.asarray(logits, dtype=float), np.asarray(targets)
    two, three = margins(z, y)
    if not (np.sort(y, axis=1) == np.sort(y[0])).all():
        raise ValueError("Unmatched label counts")

    def error(x):
        x = np.exp(x - x.max(-1, keepdims=True))
        p = x / x.sum(-1, keepdims=True)
        return 1 - np.take_along_axis(p, y[..., None], axis=-1)[..., 0].mean(1)

    # Center within the candidate, before computing the softmax.
    return {
        "hard": error(z),
        "center": error(z - z.mean(1, keepdims=True)),
        "pair": -two,
        "cycle": -np.minimum(two, three),
    }


def panels(row):
    """Two disjoint orderings of the same six fact patterns, each AABBCC."""
    from cases import cases, chat
    from program import execute

    x, y, n, old, rev, _ = cases(row)
    result = []
    prompts = set()
    for shift in (0, 2):
        block = []
        for i, entry in enumerate((x, y, n, old, rev, n)):
            offset = shift + 3 * (i == 5)
            h = entry["history"]
            view = dict(
                entry, history=h[offset:] + h[:offset], id=entry["id"] + f"_rot{offset}"
            )
            assert all(record[0] < row["t"] for record in h)
            past = [z[0] // 1000 for z in h if z[1] == row["k"]]
            if len(set(past)) != len(past):
                raise ValueError("Displayed target timestamps collide")
            assert execute(view, [True, "latest", 2])[0] == view["g"]
            prompts.add(chat(view)[1]["content"])
            block.append(view)
        assert sorted(v["g"] for v in block) == [0, 0, 1, 1, 2, 2]
        result.append(block)
    assert len(prompts) == 12
    return result
