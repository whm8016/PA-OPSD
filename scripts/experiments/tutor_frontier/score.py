"""Local-only recomputation from held responses. All task rows count, grouped by problem for uncertainty."""

from pathlib import Path
from collections import defaultdict, Counter
import sys, json
import numpy as np
from scipy.stats import binomtest, rankdata
from .prepare import read, save, sha, stem
from .task import calc, contrast

FLAG = "6214 6845 4564 116 3349 1157 3054 7401 7314 5670 2975 3268 3607 1240 5625 2349 2646 6246 7432".split()
TASKS = ["test", "xes", "svamp"]
ARMS = [
    "start",
    "adaptive",
    "frozen",
    "uniform",
    "open_adaptive",
    "open_frozen",
    "open_uniform",
]


def binary(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=int)
    m = np.zeros((2, 2), int)
    np.add.at(m, (y, p), 1)
    return dict(
        matrix=m.tolist(),
        accuracy=float((y == p).mean()),
        recall=(m.diagonal() / m.sum(1).clip(min=1)).tolist(),
        macro_f1=float((2 * m.diagonal() / (m.sum(1) + m.sum(0)).clip(min=1)).mean()),
    )


def auc(y, v):
    ranks = rankdata(v)
    n = sum(y)
    return float((np.sum(ranks[y]) - n * (n + 1) / 2) / (n * (len(y) - n)))


def records(path, ids, ref):
    vals = read(path)
    assert len(vals) == len(ids) and [r["id"] for r in vals] == ids
    sequences = [r["tokens"] for r in vals]
    if ref:
        assert sequences == ref
    else:
        ref.extend(sequences)
    return {r["id"]: r for r in vals}


def rates(keys, res, blind):
    group = []
    for k in keys:
        arr = [res[i] for i in k["ids"]]
        assert len({tuple(x["tokens"]) for x in arr}) == (2 if blind else 4)
        if blind:
            assert (
                arr[0]["tokens"] == arr[1]["tokens"]
                and arr[2]["tokens"] == arr[3]["tokens"]
            )
        group.append(arr)
    z = np.array([[v["logit"] for v in row] for row in group])
    raw = np.array([[v["raw"] for v in row] for row in group])
    mass = np.array([[v["mass"] for v in row] for row in group])
    assert np.isfinite(z).all() and z.shape == (len(keys), 4)
    labels = np.array([1, 1, 0, 0])
    hit = (z > 0) == labels
    strict = raw == np.array([32664, 32664, 28726, 28726])
    assert np.all((z[:, ::2] == z[:, 1::2])) if blind else True
    all4 = hit.all(1)
    perop = {
        o: [
            int(all4[[x["op"] == o for x in keys]].sum()),
            sum(x["op"] == o for x in keys),
        ]
        for o in "+-*/"
    }
    return (
        dict(
            n=len(keys),
            ok=int(all4.sum()),
            strict=int(strict.all(1).sum()),
            cells=hit.sum(0).tolist(),
            instability=int((hit[:, ::2] != hit[:, 1::2]).sum()),
            by_op=perop,
            mass=float(mass.mean()),
            min_mass=float(mass.min()),
            outside=int((~np.isin(raw, [28726, 32664])).sum()),
            ties=int((z == 0).sum()),
            point=binary(np.tile(labels, len(keys)), (z > 0).flatten()),
        ),
        all4,
        z,
    )


def transfer(step, keys, res):
    pred = np.array([res[x["id"]]["logit"] for x in step])
    y = np.array([keys[x["id"]]["correct"] for x in step], dtype=bool)
    index = defaultdict(list)
    for i, x in enumerate(step):
        index[(x["q"], x["step"])].append(i)
    clean = np.array([g[0] for g in index.values() if len(set(y[g])) == 1])
    rows = {}
    for name, idx in [("all", np.arange(len(pred))), ("unambiguous", clean)]:
        rows[name] = dict(
            n=len(idx), auroc=auc(y[idx], pred[idx]), **binary(y[idx], pred[idx] > 0)
        )
    return rows


def one(p, seed, d):
    root = p / ("eval" + str(seed))
    out = root / "result"
    assert (root / "exitcode").read_text().strip() == "0"
    receipt = read(out / "receipt.json")
    assert receipt["verified"]
    inputs = p / "eval01"
    assert read(out / "config.json")["data"] == sha(inputs / "manifest.json")
    keys = read(p / "data01/keys.json")
    data = {k: read(inputs / (k + ".json")) for k in TASKS + ["step"]}
    ids = {k: [x["id"] for x in rows] for k, rows in data.items()}
    refs = defaultdict(list)
    checks = {}
    unique = set()
    for arm, tag in receipt["alias"].items():
        if arm == "start":
            target = read(out / "binding.json")["parent"]
        else:
            run = ("open" if arm.startswith("open_") else "cycle") + str(seed)
            target = read(p / run / "result/receipt.json")["models"][
                arm.split("_")[-1]
            ]["sha"]
        assert target == read(out / (tag + "_done.json"))["sha"]
        checks[arm] = dict(hash=target, source=tag)
        if tag in unique:
            continue
        unique.add(tag)
        info = {}
        arrays = {}
        for t in TASKS:
            for mask in (False, True):
                key = t + ("_mask" if mask else "")
                values = records(out / (tag + "_" + key + ".json"), ids[t], refs[key])
                info[key], arrays[key], arrays[key + "_z"] = rates(
                    keys[t], values, mask
                )
        steprows = records(out / (tag + "_step.json"), ids["step"], refs["step"])
        info["step"] = transfer(data["step"], read(p / "eval01_stepkey.json"), steprows)
        arrays["step"] = np.array([steprows[k]["logit"] for k in ids["step"]])
        save(d / f"{seed}_{tag}.json", info)
        np.savez(d / f"{seed}_{tag}.npz", **arrays)
        print(
            seed,
            tag,
            [(info[k]["ok"], info[k + "_mask"]["ok"]) for k in TASKS],
            round(info["step"]["all"]["macro_f1"], 4),
        )
    save(d / f"{seed}_map.json", checks)


def compare(delta, groups):
    delta = np.asarray(delta)
    unique, idx = np.unique(groups, return_inverse=True)
    idx = idx.reshape(-1)
    rng = np.random.default_rng(42)
    vals = np.bincount(idx, weights=delta.mean(0))
    num = np.bincount(idx)
    ds = []
    for _ in range(100):
        s = rng.integers(0, len(vals), (100, len(vals)))
        ds.extend(vals[s].sum(1) / num[s].sum(1))
    return dict(
        mean=float(delta.mean()),
        seeds=delta.mean(1).tolist(),
        ci=np.quantile(ds, [0.025, 0.975]).tolist(),
        clusters=len(num),
        n=len(idx),
    )


def combine(p, folder, seeds):
    keys = read(p / "data01/keys.json")
    sets = {t: np.ones(len(v), bool) for t, v in keys.items()}
    train = {
        (x["a"], x["b"])
        for k in range(1, 4)
        for x in read(p / f"data01/packet/round{k}.json")
    }
    for t in TASKS:
        sets[t + "_new"] = np.asarray([(x["a"], x["b"]) not in train for x in keys[t]])
    sets["xes_clean"] = np.asarray([x["index"] not in FLAG for x in keys["xes"]])
    logs = {}
    z = {}
    for seed in seeds:
        for a in ARMS:
            s = 42 if a == "start" else seed
            v = read(folder / f"{s}_map.json")[a]["source"]
            name = folder / f"{s}_{v}"
            logs[seed, a] = read(name.with_suffix(".json"))
            z[seed, a] = dict(np.load(name.with_suffix(".npz")))
    scores = {}
    contrasts = {}
    for key, sel in sets.items():
        t = key.split("_")[0]
        group = [
            stem(x["q"] + " " + x["goal"])
            for x, b in zip(keys[t], sel, strict=True)
            if b
        ]
        results = defaultdict(dict)
        matrices = {}
        for a in ARMS:
            for suffix in ["", "_mask"]:
                arr = np.stack([z[s, a][t + suffix][sel] for s in seeds]).astype(float)
                matrices[a + suffix] = arr
                results[a + suffix] = dict(
                    n=arr.shape[1],
                    wins=arr.sum(1).astype(int).tolist(),
                    rate=arr.mean().item(),
                )
        scores[key] = dict(results)
        contrasts[key] = {}
        for a, b in [
            ("adaptive", "start"),
            ("adaptive", "start_mask"),
            ("adaptive", "frozen"),
            ("adaptive", "uniform"),
            ("open_adaptive", "open_frozen"),
            ("open_adaptive", "open_uniform"),
            ("adaptive_mask", "start_mask"),
            ("adaptive", "adaptive_mask"),
        ]:
            contrasts[key][a + "-" + b] = compare(matrices[a] - matrices[b], group)
    macros = {
        a: np.mean([scores[t][a]["rate"] for t in TASKS]).item() for a in scores["test"]
    }
    natural = {
        a: {
            g: {
                k: [logs[s, a]["step"][g][k] for s in seeds]
                for k in ("accuracy", "macro_f1", "auroc", "n")
            }
            for g in ["all", "unambiguous"]
        }
        for a in ARMS
    }
    for a in ARMS:
        print(
            a,
            round(macros[a], 4),
            round(macros[a + "_mask"], 4),
            np.round(natural[a]["all"]["macro_f1"], 3),
        )
    save(
        folder / "aggregate.json",
        dict(
            scores=scores,
            contrasts=contrasts,
            equal_task=macros,
            step=natural,
            seeds=seeds,
        ),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    folder = root / sys.argv[2]
    folder.mkdir(exist_ok=True)
    if sys.argv[3] == "all":
        combine(root, folder, [42, 314, 2718])
    else:
        one(root, int(sys.argv[3]), folder)
