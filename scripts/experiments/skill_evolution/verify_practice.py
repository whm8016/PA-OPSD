import hashlib
import random
import sys

import numpy as np
from cases import cases
from verify import read, root, soft


def audit(name):
    d = root / name
    assert int((d / "exitcode").read_text()) == 0
    traces = sorted(d.glob("*_trace.json"))
    smoke = "smoke" in name
    assert len(traces) == ((1 if name.startswith("outcome") else 3) if smoke else 9)
    reports = {}
    shared = {}
    parents = {}
    for f in traces:
        key = f.stem[:-6]
        arm = "".join(c for c in key.split("_")[0] if c.isalpha())
        i = int(key[-1])
        seed = int(key.split("_")[0][len(arm) :])
        a = read(f)
        assert (
            a["program"] == [True, "latest", 2]
            and a["parent_same"]
            and a["reloaded"]
            and a["effective"] > 0
        )
        assert a["parent"] == parents.get(
            (arm, seed), read(d / "config.json")["teacher"]
        )
        assert (
            a["child"]
            == hashlib.sha256(
                (d / key / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
        )
        parents[arm, seed] = a["child"]
        if arm == "outcome":
            source = root / ("practice_smoke01" if smoke else f"practice{seed}")
            peer = read(source / f"random{seed}_r{i}_trace.json")
            for left, right in zip(a["steps"], peer["steps"], strict=True):
                assert all(left[k] == right[k] for k in ("uid", "labels", "chosen"))
                assert [
                    j
                    for j, (p, q) in enumerate(
                        zip(left["ps"], right["ps"], strict=True)
                    )
                    if p != q
                ] == [6, 7]
        xs = read(d / f"data03/learn{i}.json")
        if smoke:
            xs = xs[:1]
        rng = random.Random(seed + i)
        rng.shuffle(xs)
        counts = np.zeros(3, int)
        maxdiff = 0
        for x, s in zip(xs, a["steps"], strict=True):
            assert s["uid"] == x["uid"] and len(s["ps"]) == 12
            assert s["ps"] == shared.setdefault(s["uid"], s["ps"])
            g = [z["g"] for z in cases(x)]
            labels = [
                g[0],
                g[1],
                2,
                g[5],
                g[3],
                g[4],
                1 - g[3],
                1 - g[4],
                2,
                2,
                g[3],
                g[4],
            ]
            assert s["labels"] == labels
            prob = np.array(s["prob"])[np.arange(12), labels]
            for j in (0, 2, 4):
                other = bool(s["chosen"][j] >= 6)
                assert s["chosen"][j : j + 2] == [j + 6 * other, j + 1 + 6 * other]
                counts[j // 2] += other
                if arm == "fixed":
                    assert not other
                elif arm in ("random", "outcome"):
                    assert other == (rng.random() < 0.5)
                else:
                    diff = prob[j : j + 2].sum() - prob[j + 6 : j + 8].sum()
                    assert abs(diff) < 1e-6 or (diff > 0) == other
            z = soft(np.array(s["student"]))
            t = np.array(labels)[s["chosen"]]
            maxdiff = max(
                maxdiff,
                float(np.max(np.abs((z - np.eye(3)[t]) / 6 - np.array(s["direct"])))),
            )
            assert (
                maxdiff < 1e-6
                and abs(-np.log(z[range(6), t]).mean() - s["loss"]) < 1e-5
                and s["grad"] > 0
                and s["lr"] == 3e-5
            )
        reports[key] = {
            "steps": len(xs),
            "alternates": counts.tolist(),
            "max_gradient_error": maxdiff,
            "min_grad": min(t["grad"] for t in a["steps"]),
            "effective": a["effective"],
            "child": a["child"],
        }
    (root / (name + ".review.json")).write_text(
        __import__("json").dumps(reports, indent=1)
    )
    print(name, len(traces), max(r["max_gradient_error"] for r in reports.values()))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        audit(name)
