import sys
from pathlib import Path

import numpy as np
import run as r
from cases import rows
from learn import read, train
from program import probe


def decide(xs, old, new):
    def pack(z):
        v = np.array([e["a"] == e["g"] for e in z]).reshape(-1, 6)
        return np.stack([v.all(1), v[:, 0], v[:, 2]], axis=1).astype(float)

    d = pack(new) - pack(old)
    codes = np.unique([x["k"] for x in xs[::6]], return_inverse=True)[1].reshape(-1)
    u = np.eye(codes.max() + 1)[codes]
    w = np.random.default_rng(20261213).multinomial(
        u.shape[1], np.ones(u.shape[1]) / u.shape[1], size=10000
    )
    ci = np.quantile(w @ (u.T @ d) / (w @ u.sum(0))[:, None], [0.025, 0.975], axis=0)
    passed = bool(ci[0, 0] > 0 and d[:, 1].sum() >= 0 and d[:, 2].sum() >= 0)
    return {"passed": passed, "interval": ci.tolist(), "diff": d.sum(0).tolist()}


def run(i, prior):
    parent = r.start if i == 1 else Path(read(prior / "state.json")["parent"])
    r.restore(parent)
    if i == 1:
        sk = read("../probe02/skill.json")
        method = read("../probe02/admission.json")["method"]
    else:
        method, sk = probe(r, i)
    if not method:
        r.save(
            "state",
            {
                "parent": str(parent.resolve()),
                "inherited": False,
                "skill": sk,
                "teacher": r.sha(parent),
                "reason": "Not admitted, no update",
            },
        )
        print("No skill admitted, keep parent", flush=True)
        return
    sk["method"] = method
    xs = rows("confirm" + str(i))
    old, _ = r.evaluate(xs, "before")
    r.evaluate(xs, "retrieval", method, sk)
    children = {}
    for mode in sys.argv[3:]:
        path = train(parent, mode, 42, i, sk)
        results, _ = r.evaluate(xs, mode + "_after")
        children[mode] = dict(path=str(path.resolve()), **decide(xs, old, results))
        r.save("candidates", children)
        print(mode, children[mode], flush=True)
    chosen = children["evolve"]
    r.save(
        "state",
        {
            "parent": chosen["path"] if chosen["passed"] else str(parent.resolve()),
            "inherited": chosen["passed"],
            "skill": sk,
            "teacher": r.sha(parent),
        },
    )


if __name__ == "__main__":
    r.init()
    run(int(sys.argv[1]), Path(sys.argv[2]))
