"""Reconstruct the head from traces with NumPy, including optimizer restarts."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from aggregate import read, root
from prepare import digest


def soft(x):
    t = np.exp(x - x.max(-1, keepdims=True))
    return t / t.sum(-1, keepdims=True)


def audit(out):
    cfg = read(out / "config.json")
    assert not cfg["smoke"] and read(out / "status.json")["complete"]
    files = read(out / "manifest.json")["files"]
    assert all(digest(Path(f)) == h for f, h in files.items())
    folder = Path(cfg["features"])
    if cfg.get("center_learn1"):
        h = (
            torch.load(folder / "learn1.pt", weights_only=True)
            .numpy()[:, :896]
            .astype(float)
        )
        mean = (h / np.linalg.norm(h, axis=1, keepdims=True)).mean(0)
        assert np.allclose(
            torch.load(out / "center.pt", weights_only=True).numpy(), mean, atol=1e-12
        )

    def load(n):
        x = (
            torch.load(folder / (n + ".pt"), weights_only=True)
            .numpy()
            .astype("float64")
        )
        features = x[:, :896] / np.linalg.norm(x[:, :896], axis=1, keepdims=True)
        if cfg.get("center_learn1"):
            features = features - mean
            features /= np.linalg.norm(features, axis=1, keepdims=True)
        return (
            features,
            np.zeros_like(x[:, 896:899]) if cfg.get("standalone") else x[:, 896:899],
            read(folder / (n + "_inputs.json"))["ids"],
        )

    course = {}
    for i in range(1, 4):
        f = load("learn" + str(i))
        teacher = read(root / f"round0{i}/uniform42_r{i}_targets.json")
        assert f[2] == [r["id"] for r in teacher]
        source = read(root / ["probe02", "round02", "round03"][i - 1] / "source.json")
        raw = load("source" + str(i))
        assert raw[2] == [r["id"] for r in source]
        course[i] = (
            f,
            np.array([r["g"] for r in teacher]),
            soft(np.array([r["teacher"] for r in teacher])),
            raw,
            np.array([r["g"] for r in source]),
        )
    tests = {k: load(k) for k in ["external01", "fresh01", "final"]}
    summary = read(out / "results.json")
    order = {}
    check = {}
    for mode in cfg["modes"]:
        for seed in cfg["seeds"]:
            tag = mode + str(seed)
            trace = read(out / (tag + "_trace.json"))
            states = torch.load(out / (tag + ".pt"), weights_only=True).numpy()
            w = np.zeros((3, 896))
            worst = 0
            direct = 0
            focus = []
            for i in range(1, 4):
                (x, b, ids), g, p, (u, v, _), truth = course[i]
                a = (v + u @ w.T).argmax(1)
                low = int(np.argmin([(a[truth == j] == j).mean() for j in range(3)]))
                label = (
                    low if mode.endswith("Weak") else 2 if "Balanced" in mode else -1
                )
                focus.append(label)
                assert trace["history"][i - 1]["choice"] == label
                steps = [k for k in trace["steps"] if k["round"] == i]
                seq = [k["index"] for k in steps]
                assert (
                    sorted(seq) == list(range(48))
                    and order.setdefault((seed, i), seq) == seq
                )
                m = np.zeros_like(w)
                s = np.zeros_like(w)
                for t, r in enumerate(steps, 1):
                    ix = slice(6 * r["index"], 6 * r["index"] + 6)
                    assert ids[ix.start] == r["uid"] + "_real"
                    y = g[ix]
                    q = p[ix].copy()
                    if mode.startswith("repair"):
                        bad = q.argmax(1) != y
                        q[bad] = np.eye(3)[y[bad]]
                    elif mode.startswith("sft"):
                        q = np.eye(3)[y]
                    weights = np.where(y == label, 2.5, 1.0)
                    weights /= weights.sum()
                    z = b[ix] + x[ix] @ w.T
                    dz = (soft(z) - q) * weights[:, None]
                    assert np.allclose(q, r["target"], atol=1e-10)
                    assert np.allclose(weights, r["weights"], atol=1e-10)
                    direct = max(
                        direct, float(np.max(np.abs(dz - np.array(r["direct"]))))
                    )
                    grad = dz.T @ x[ix]
                    m = 0.9 * m + 0.1 * grad
                    s = 0.999 * s + 0.001 * grad**2
                    w -= 0.01 * m / (1 - 0.9**t) / (np.sqrt(s / (1 - 0.999**t)) + 1e-8)
                worst = max(worst, float(np.max(np.abs(w - states[i - 1]))))
            assert worst < 1e-8 and direct < 1e-8
            for n, (x, b, ids) in tests.items():
                records = read(out / f"{tag}_{n}.json")
                assert ids == [r["id"] for r in records]
                a = (b + x @ w.T).argmax(1)
                assert np.array_equal(a, [r["a"] for r in records])
                ok = a == np.array([r["g"] for r in records])
                if n == "final":
                    ok = ok.reshape(-1, 6).all(1)
                assert ok.sum() == summary[tag][n]["hit"]
            check[tag] = {
                "weight_error": worst,
                "gradient_error": direct,
                "focus": focus,
                "grad_min": min(t["grad"] for t in trace["steps"]),
                "l2": float(np.linalg.norm(w)),
            }
    with (out / "independent.json").open("x", encoding="utf8") as f:
        json.dump(check, f, indent=2)
    print(
        len(check),
        max(z["weight_error"] for z in check.values()),
        max(z["gradient_error"] for z in check.values()),
        min(z["grad_min"] for z in check.values()),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
