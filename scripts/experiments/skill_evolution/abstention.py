"""Does a missing-record correction reject existing, conflicting records?
Exploratory analysis of saved action logits only. No changes to labels, prompts, or weights.
"""

import json
import sys
from pathlib import Path

import numpy as np
from aggregate import clustered, read, root
from prepare import digest
from recheck import folds
from selection_audit import logp


def fit(z, y, cap):
    grid = np.arange(-96, 97) / 8
    actions = (z[None] + grid[:, None, None] * np.array([0, 0, 1])).argmax(2)
    rejects = (actions[:, y != 2] == 2).mean(1)
    hits = (actions == y).sum(1)
    ok = rejects <= cap
    if not ok.any():
        raise ValueError("grid cannot meet risk cap")
    return float(min(grid[ok & (hits == hits[ok].max())], key=abs))


def apply(z, bias):
    return (z + [0, 0, bias]).argmax(1)


def main(out):
    out.mkdir(exist_ok=False, parents=True)
    files = {}

    def get(f):
        files[str(f)] = digest(f)
        return read(f)

    def save(n, a):
        (out / (n + ".json")).write_text(json.dumps(a, indent=1), encoding="utf8")

    dev = get(root / "external01.json")
    clock = get(root / "clock03.json")
    assert len(clock) == 192 and len(dev) == 288
    assert not {x["uid"] for x in dev} & {x["uid"] for x in clock}
    groups = folds(dev)
    y = np.array([x["g"] for x in dev])
    vy = np.array([j for x in clock for j in (x["g"], 1 - x["g"], x["g"])])
    assert np.isin(vy, [0, 1]).all()
    check = {}
    tables = {}
    detail = {}
    for model in ["evolve2", "sft2", "evolve3", "p_42_random_3", "p_42_adaptive_3"]:
        directory = "practice_eval01" if model.startswith("p_") else "locked01"
        a = get(root / directory / (model + "_kc.json"))
        b = get(root / "clock_eval01" / (model + "_kc.json"))
        assert [x["id"] for x in a] == [x["id"] for x in dev]
        assert [x["id"] for x in b] == [
            x["id"] + "_" + v for x in clock for v in ("real", "switch", "control")
        ]
        for x in a + b:
            assert check.setdefault(x["id"], x["tokens"]) == x["tokens"]
        assert [x["g"] for x in a] == y.tolist() and [x["g"] for x in b] == vy.tolist()
        z, u = [logp(np.array([x["p"] for x in data])) for data in (a, b)]
        assert np.array_equal(z.argmax(1), [x["a"] for x in a])
        assert np.array_equal(u.argmax(1), [x["a"] for x in b])
        zero = (u.argmax(1) == vy).reshape(-1, 3).all(1)
        for name, cap in [
            ("raw", None),
            ("fit", 1.0),
            ("risk05", 0.05),
            ("risk02", 0.02),
        ]:
            tag = model + "/" + name
            bias = 0 if cap is None else fit(z, y, cap)
            cv = np.empty_like(y)
            shifts = []
            for k in range(5):
                j = groups == k
                shift = 0 if cap is None else fit(z[~j], y[~j], cap)
                shifts.append(shift)
                cv[j] = apply(z[j], shift)
            q = apply(u, bias)
            ok = (q == vy).reshape(-1, 3).all(1)
            tables[tag] = {
                "dev_correct": int((cv == y).sum()),
                "absent_correct": int((cv[y == 2] == 2).sum()),
                "false_reject": int((cv[y != 2] == 2).sum()),
                "shifts": shifts,
                "shift_all_for_clock": bias,
                "clock_pass": int(ok.sum()),
                "clock_reject": int((q == 2).sum()),
                "clock_single": int((q == vy).sum()),
                "clock_vs_raw": clustered(ok * 1.0 - zero, [x["skill"] for x in clock]),
            }
            detail[tag] = {"cv": cv.tolist(), "clock": q.tolist()}
            print(
                tag,
                *[
                    tables[tag][k]
                    for k in (
                        "dev_correct",
                        "absent_correct",
                        "false_reject",
                        "shift_all_for_clock",
                        "clock_pass",
                        "clock_reject",
                    )
                ],
            )
    save("results", tables)
    save("predictions", detail)
    save(
        "manifest",
        {
            "files": files,
            "dev": [x["id"] for x in dev],
            "fold": groups.tolist(),
            "clock": [x["id"] for x in b],
            "grid": [-12, 12, 0.125],
            "seed": 121313,
            "status": "complete",
            "api": 0,
            "updates": 0,
            "code": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
