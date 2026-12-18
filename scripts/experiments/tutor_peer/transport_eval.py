"""Recheck raw scoring files; contrast each selector against its permutation counterpart."""

from pathlib import Path
import sys
import numpy as np
from .policy import (
    sha,
    load,
    read,
    write,
    dump,
    ROOT,
    OLD,
    SEEDS,
    NAMES,
    PACK,
    evidence,
    load_data,
)
from .transfer import POOLS, prepare
from .diagnose import pair
from ..study_cards.harness.cross_scores import vector


def rebind(root, name, candidates):
    archive = load(ROOT / "tutor_claims_20261216_r1/archive01/summary.json")
    source = load(root / "pool01/source.json")
    prior = load(root / "score01/receipts.json")["protocol"]
    cache = []
    hashes = {}
    for j, p in enumerate(POOLS[name]):
        d = ROOT / p / "evaluation"
        manifest = archive["sources"][p]
        cfg = load(d / "config.json")
        assert all(cfg[k] == prior[k] == v for k, v in archive["protocol"].items())
        assert prior["ids"] == cfg["ids"] == [r["id"] for r in candidates]
        assert (
            sha(d / "config.json") == manifest["config"]
            and sha(d / "scores.jsonl") == manifest["grades"]
        )
        arm = p.split("/")[-1]
        f = ROOT / manifest["source"]
        assert (
            sha(f)
            == source[p]["response"]
            == cfg["sha256"][arm]
            == manifest["response"]
        )
        assert all(
            row["content"] == r["text"][j] and r["id"] == row["id"]
            for r, row in zip(candidates, read(f), strict=True)
        )
        scores = {
            r["id"]: vector(r["content_scores"]).tolist()
            for r in read(d / "scores.jsonl")
            if r["arm"] == arm
        }
        assert len(scores) == 140
        cache.append(scores)
        hashes[p] = manifest
    return [[s[r["id"]] for s in cache] for r in candidates], hashes


def interval(rows, coef):
    nz = np.maximum(coef, 0)
    return pair(rows, nz, nz - coef, np.arange(140))


def analyze(root, out, name, rows, raw, lookup, sims):
    primary = name == "main"
    size = 6 if primary else len(POOLS[name])
    I = np.eye(size)
    qs = [r["qid"] for r in rows]
    pool = root / "pool01"
    ws = np.load(pool / "weights.npz")
    W = sims["w"].reshape(-1, 516)
    if primary:
        cases = read(root / "score01/1216.jsonl")
        responses = [r["texts"] for r in raw]
        grades = [r["scores"] for r in cases]
    else:
        cases = read(pool / (name + ".jsonl"))
        responses = [r["text"] for r in cases]
    inputs = [
        dict(id=z["id"], public=z["public"], texts=t)
        for z, t in zip(raw, responses, strict=True)
    ]
    a = [evidence(t, prepare(t), lookup) for t in inputs]
    assert [t["q"] for t in a] == qs == [t["q"] for t in cases]
    assert all(
        t["id"] == r["id"] and t["risk"] == r["risk"] and t["backed"] == r["backed"]
        for t, r in zip(a, cases, strict=True)
    )
    assert all(len(set(t)) == size for t in responses)
    X = np.stack([t["X"] for t in a]).reshape(-1, 516)
    b = np.stack([t["base"] for t in a])
    null = ((W @ X.T).reshape(200, 5, 2, 140, size) + b).argmax(-1)
    boot = I[null]
    Z = boot.mean(1)
    if primary:
        assert np.array_equal(null, sims["choices"])
    names = [k[5:] for k in ws.files if k.startswith("1216_")]
    D = {}
    allpicks = {}
    for seed in SEEDS:
        orig = read(root / "score01" / (str(seed) + ".jsonl")) if primary else cases
        for k in names:
            key = str(seed) + "_" + k
            z = ((X @ ws[key]).reshape(140, size) + b).argmax(1)
            assert list(z) == [t["pick"][k if primary else key] for t in orig]
            allpicks[key] = z.tolist()
    for k in names:
        D[k] = I[[allpicks[str(seed) + "_" + k] for seed in SEEDS]].mean(0)
    if not primary:
        for j in range(20):
            for k, v in enumerate(["live", "fixed"]):
                assert list(null[j, 0, k]) == [
                    t["pick"]["null" + str(j) + "_" + v] for t in cases
                ]
        grades, hashes = rebind(root, name, cases)
        dump(out / (name + "_receipts.json"), hashes)
    D["shuffled_live"] = Z[:, 0].mean(0)
    D["shuffled_fixed"] = Z[:, 1].mean(0)
    D["shuffle20_live"] = boot[:20, 0, 0].mean(0)
    D["shuffle20_fixed"] = boot[:20, 0, 1].mean(0)
    D["random_choice"] = np.ones((140, size)) / size
    for j, tag in enumerate(NAMES if primary else POOLS[name]):
        D["single_" + tag] = np.tile(I[j], (140, 1))
    data = [
        dict(
            id=t["id"],
            q=t["q"],
            scores=gr,
            risk=t["risk"],
            backed=t["backed"],
            text=tx,
            choice={k: v[i] for k, v in allpicks.items()},
        )
        for i, (t, gr, tx) in enumerate(zip(a, grades, responses, strict=True))
    ]
    write(out / (name + ".jsonl"), data)
    avg = np.array([[s[4] if s else np.nan for s in g] for g in grades])
    risk = np.array([t["risk"] for t in a])
    backed = np.array([t["backed"] for t in a])
    true = D["live3"] - D["fixed3"]
    null_d = Z[:, 0] - Z[:, 1]
    results = {}
    errors = {}
    for k, v in D.items():
        results[k] = dict(
            bounds=interval(data, v)["bounds"],
            risk=float((v * risk).sum()),
            backed=float((v * backed).sum()),
        )
    for i, j in [
        ("live3", "fixed3"),
        ("live3", "consensus"),
        ("live3", "strong_fixed"),
        ("balance_live", "balance_fixed"),
        ("without_live", "without_fixed"),
        ("axis_live", "axis_fixed"),
        ("kept", "consensus"),
        ("shuffled_live", "shuffled_fixed"),
        ("shuffle20_live", "shuffle20_fixed"),
        ("live3", "shuffled_live"),
        ("fixed3", "shuffled_fixed"),
        ("live3", "random_choice"),
    ]:
        errors[i + "-" + j] = interval(data, D[i] - D[j])
    errors["net"] = interval(data, true - null_d.mean(0))

    def delta(v):
        x = np.nan_to_num(avg) * v
        return np.stack(
            [
                (x + np.isnan(avg) * np.where(v >= 0, v * t, v * (6 - t))).sum((-1, -2))
                / 140
                for t in (1.0, 5.0)
            ],
            axis=-1,
        )

    residual = delta(true - null_d)
    assert np.allclose(delta(true - null_d.mean(0)), errors["net"]["bounds"])
    np.save(out / (name + "_null.npy"), null)
    return dict(
        methods=results,
        tests=errors,
        missing=int(np.isnan(avg).sum()),
        tail=[(1 + int((residual[:, k] <= 1e-10).sum())) / 201 for k in [1, 0]],
        null_quantiles=np.quantile(delta(null_d), [0.025, 0.5, 0.975], axis=0).tolist(),
    )


def run(out):
    out.mkdir()
    root = out.parent
    for name in ["pool01", "repeat01"]:
        for f, h in load(root / name / "lock.json").items():
            assert sha(Path(f)) == h
    rows, L = load_data(OLD / "encode01")
    raw = read(PACK / "public.jsonl")
    f = root / "pool01"
    vecs = dict(
        zip(load(f / "encoder.json")["texts"], np.load(f / "vectors.npy"), strict=True)
    )
    sims = dict(np.load(root / "repeat01/fits.npz"))
    table = {}
    for name in ["main", "six", "four"]:
        table[name] = analyze(
            root,
            out,
            name,
            rows[420:],
            raw,
            L if name == "main" else {**L, **vecs},
            sims,
        )
        print(
            name,
            "tail",
            table[name]["tail"],
            "net",
            table[name]["tests"]["net"],
            flush=True,
        )
    dump(out / "results.json", table)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
