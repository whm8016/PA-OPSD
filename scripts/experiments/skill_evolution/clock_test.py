"""Exploratory sensitivity to a single timestamp swap, with an irrelevant swap placebo."""

import sys
from copy import deepcopy
from pathlib import Path

import run as r
from learn import read

import external


def make(x):
    same = sorted(
        [j for j, k in enumerate(x["concepts"]) if k == x["skill"]],
        key=lambda j: x["history"][j][0],
        reverse=True,
    )
    other = [j for j, k in enumerate(x["concepts"]) if k != x["skill"]]
    a = same[0]
    b = next(j for j in same if x["history"][j][2] != x["history"][a][2])
    for kind, pair in [("real", None), ("switch", (a, b)), ("control", other[:2])]:
        z = deepcopy(x)
        z["id"] += "_" + kind
        if pair:
            u, v = pair
            h = z["history"]
            h[u][0], h[v][0] = h[v][0], h[u][0]
        z["g"] = 1 - max(z["history"][j] for j in same)[2]
        assert (z["g"] != x["g"]) == (kind == "switch")
        assert all(
            o[1:] == p[1:] for o, p in zip(z["history"], x["history"], strict=True)
        )
        assert sorted(o[0] for o in z["history"]) == sorted(o[0] for o in x["history"])
        yield z


def main(tags):
    f = Path("clock03.json")
    assert (
        r.sha(f) == "06bfc5729686848f520db49d80140af855af3755ed9f5e21e2564844cdc4bab6"
    )
    xs = [y for x in read(f) for y in make(x)]
    assert len(xs) == 576
    ck = {
        **read("../locked01/checkpoints.json"),
        **read("../practice_eval01/checkpoints.json"),
    }
    r.init()
    for t in tags:
        m = ck[t]
        path = Path(m["path"])
        assert r.sha(path) == m["sha"]
        r.restore(path)
        external.evaluate(xs, t)


if __name__ == "__main__":
    main(sys.argv[1:])
