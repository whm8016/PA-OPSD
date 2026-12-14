"""Mechanism probe only. Train a small reader on archived soft teacher distributions.
Its input is a numerical representation of public card fields; it never edits Qwen.
"""

import json
import random
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import torch
from aggregate import clustered, read, root
from cases import cases
from prepare import digest
from program import execute
from torch.nn import functional as F
from verified_targets import targets_for, weights_for

MODES = ("uniform", "repair", "sft")
MODES += tuple(k + "Balanced" for k in MODES)
SEEDS = (42, 314, 2718)


def inputs(xs):
    features = []
    for x in xs:
        times = [z[0] // 1000 for z in x["history"]]
        key = x.get("skill", x["k"])
        records = []
        for j, (_, k, y) in enumerate(x["history"]):
            candidate = x["concepts"][j] if "concepts" in x else k
            sim = SequenceMatcher(
                None, str(key), str(candidate), autojunk=False
            ).ratio()
            rank = sum(t < times[j] for t in times) / 5
            records.append([sim, rank, y])
        features.append(records)
    return torch.tensor(features, dtype=torch.float64)


def predict(x, w):
    # Score every record with the same two weights, and learn a separate no-match logit.
    s = w[0] * x[:, :, 0] + w[1] * x[:, :, 1]
    a = x[:, :, 2].bool()
    return torch.stack(
        (
            s.masked_fill(~a, -20).amax(1),
            s.masked_fill(a, -20).amax(1),
            w[2].expand(len(s)),
        ),
        1,
    )


def load_data(i, files):
    def get(p):
        files[str(p)] = digest(p)
        return read(p)

    folder = root / f"round0{i}"
    tag = f"uniform42_r{i}"
    rows = [x for r in get(root / "data03" / f"learn{i}.json") for x in cases(r)]
    q = get(folder / (tag + "_targets.json"))
    check = get(folder / (f"evolve42_r{i}_targets.json"))
    assert q == check
    seq = get(folder / (tag + "_steps.json"))
    assert [(x["id"], x["g"]) for x in rows] == [(x["id"], x["g"]) for x in q]
    assert all(execute(x, [True, "latest", 2])[0] == x["g"] for x in rows)
    y = torch.tensor([x["g"] for x in rows])
    z = torch.tensor([x["teacher"] for x in q], dtype=torch.float64)
    assert torch.allclose(
        z.softmax(1), torch.tensor([x["target"] for x in q], dtype=z.dtype), atol=1e-6
    )
    indexes = {row["uid"]: j for j, row in enumerate(rows) if j % 6 == 0}
    assert len(indexes) == 48 and set(indexes) == {s["uid"] for s in seq["steps"]}
    trace = []
    for s in seq["steps"]:
        lo = indexes[s["uid"]]
        sl = slice(lo, lo + 6)
        assert rows[lo + 2]["view"] == "absent"
        student = torch.tensor(s["student"], dtype=z.dtype, requires_grad=True)
        assert all(t["public"][-3:] == [151644, 77091, 198] for t in q[sl])
        entry = {
            "uid": s["uid"],
            "pC": float(student.detach().softmax(-1)[2, 2]),
            "teacherC": float(z[lo + 2].softmax(-1)[2]),
        }
        for mode in MODES:
            t = targets_for(z[sl], y[sl], mode)
            weights = weights_for(y[sl], mode, student)
            loss = (
                F.kl_div(student.log_softmax(-1), t, reduction="none").sum(1) * weights
            ).sum()
            g = torch.autograd.grad(loss, student)[0]
            if mode == "uniform":
                entry["error"] = float((g - torch.tensor(s["direct"])).abs().max())
                assert entry["error"] < 1e-6
            entry[mode] = float(g[2, 2])
        trace.append(entry)
    return rows, z, y, trace


def fit(inputs_by_round, seed, mode, smoke):
    w = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    steps = []
    for i, (x, z, y) in enumerate(inputs_by_round, 1):
        opt = torch.optim.AdamW([w], lr=0.1, weight_decay=0.0)
        order = list(range(len(y) // 6))
        if smoke:
            order = [0]
        random.Random(seed + i).shuffle(order)
        truth = targets_for(z, y, mode)
        for j in order:
            sl = slice(j * 6, j * 6 + 6)
            opt.zero_grad(set_to_none=True)
            logits = predict(x[sl], w)
            logits.retain_grad()
            weights = weights_for(y[sl], mode, logits)
            loss = (
                F.kl_div(logits.log_softmax(1), truth[sl], reduction="none").sum(1)
                * weights
            ).sum()
            loss.backward()
            expected = (logits.detach().softmax(1) - truth[sl]) * weights[:, None]
            err = float((expected - logits.grad).abs().max())
            assert err < 1e-10 and torch.isfinite(w.grad).all()
            before = w.detach().clone()
            opt.step()
            steps.append(
                {
                    "round": i,
                    "family_index": j,
                    "loss": loss.item(),
                    "err": err,
                    "grad_norm": float(w.grad.norm()),
                    "delta": float((w.detach() - before).norm()),
                    "weights": w.tolist(),
                }
            )
        if smoke:
            break
    assert steps[0]["grad_norm"] > 0 and steps[0]["delta"] > 0
    return w.detach(), steps


def main(out, smoke):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False, parents=True)
    files = {}

    def save(k, a):
        (out / (k + ".json")).write_text(
            json.dumps(a, ensure_ascii=False, indent=1), encoding="utf8"
        )

    conf = {
        "seeds": SEEDS,
        "modes": MODES,
        "lr": 0.1,
        "batch": 6,
        "device": "cpu",
        "smoke": smoke,
        "base": "3 scalar reader, zero init",
        "api": 0,
        "Qwen_updates": 0,
    }
    save("config", conf)
    bundles = []
    train = set()
    audit = {}
    for i in range(1, 4):
        rows, z, y, trace = load_data(i, files)
        save(f"grad{i}", trace)
        audit[i] = {
            "different": sum(t["uniform"] != t["repair"] for t in trace),
            "suppressedC": {k: sum(t[k] > 0 for t in trace) for k in MODES},
            "grad_error": max(t["error"] for t in trace),
        }
        assert not train.intersection(x["uid"] for x in rows)
        train.update(x["uid"] for x in rows)
        bundles.append((inputs(rows), z, y))
    save("audit", audit)
    print(audit, flush=True)
    pools = {}
    seen = set(train)
    for name in ("final", "external01", "fresh01"):
        path = root / ("data03/final.json" if name == "final" else name + ".json")
        files[str(path)] = digest(path)
        xs = read(path)
        assert not seen.intersection(x["uid"] for x in xs)
        seen.update(x["uid"] for x in xs)
        if name == "final":
            xs = [x for r in xs for x in cases(r)]
        else:
            for x in xs:
                hits = [
                    z
                    for z, c in zip(x["history"], x["concepts"], strict=True)
                    if c == x["skill"]
                ]
                assert max(z[0] for z in x["history"]) < x["t"]
                assert x["g"] == (1 - max(hits)[2] if hits else 2)
        pools[name] = (xs, inputs(xs), np.array([x["g"] for x in xs]))
    save(
        "manifest",
        {
            "files": files,
            "train": sorted(train),
            "pools": {n: [x["id"] for x in xs] for n, (xs, _, _) in pools.items()},
            "code": {
                n: digest(Path(__file__).with_name(n))
                for n in ("reader_probe.py", "verified_targets.py", "cases.py")
            },
        },
    )
    summary = {}
    hits = {}
    for seed in SEEDS[:1] if smoke else SEEDS:
        for mode in MODES:
            tag = mode + str(seed)
            w, steps = fit(bundles, seed, mode, smoke)
            save(tag + "_steps", steps)
            save(tag + "_weights", w.tolist())
            reload = torch.tensor(read(out / (tag + "_weights.json")), dtype=w.dtype)
            assert torch.equal(w, reload)
            scores = {}
            for n, (xs, x, y) in pools.items():
                v = predict(x, reload)
                a = v.argmax(1).numpy()
                ok = a == y
                family = ok.reshape(-1, 6).all(1) if n == "final" else ok
                hits.setdefault((n, mode), []).append(family)
                scores[n] = {
                    "hits": int(family.sum()),
                    "n": len(family),
                    "cm": np.bincount(3 * y + a, minlength=9).reshape(3, 3).tolist(),
                }
                save(
                    tag + "_" + n,
                    [
                        {"id": r["id"], "g": r["g"], "a": int(b), "logits": u}
                        for r, b, u in zip(xs, a, v.tolist(), strict=True)
                    ],
                )
            summary[tag] = scores
            print(tag, [a["hits"] for a in scores.values()], w.tolist(), flush=True)
    save("scores", summary)
    diffs = {}
    for n, (xs, _, _) in pools.items():
        groups = [x["k"] for x in xs[::6]] if n == "final" else [x["skill"] for x in xs]
        for comp in ("uniform", "sft"):
            diffs[n + "_" + comp] = clustered(
                np.mean(hits[n, "repair"], 0) - np.mean(hits[n, comp], 0), groups
            )
    save("comparisons", diffs)
    paired = {}
    for n, (xs, _, _) in pools.items():
        groups = [x["k"] for x in xs[::6]] if n == "final" else [x["skill"] for x in xs]
        for mode in MODES[:3]:
            for comp in (mode, "sftBalanced", "uniformBalanced"):
                arm = mode + "Balanced"
                if arm != comp:
                    paired[f"{n}/{arm}-{comp}"] = clustered(
                        np.mean(hits[n, arm], 0) - np.mean(hits[n, comp], 0), groups
                    )
    save("paired", paired)
    assert all(digest(Path(f)) == h for f, h in files.items())
    save(
        "status",
        {
            "state": "complete",
            "teacher_files_unchanged": True,
            "per_arm_steps": len(steps),
        },
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--smoke" in sys.argv)
