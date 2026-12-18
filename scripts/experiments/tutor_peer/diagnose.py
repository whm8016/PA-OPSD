"""After-the-fact relevance and falsification checks, separate from the trainable policy."""

from pathlib import Path
import sys
import numpy as np
from .policy import OLD, load, read, write, sha, dump, SEEDS, load_data


def summary(rows, W, idx):
    vals = []
    math = []
    risk = []
    back = []
    for i, w in zip(idx, W, strict=True):
        r = rows[i]
        v = np.array([s[4] if s else np.nan for s in r["scores"]])
        vals.append([np.sum(np.nan_to_num(v, nan=t) * w) for t in [1.0, 5.0]])
        if r["math"][0]:
            math.append(w @ np.array([s == "error" for s in r["math"]]))
        risk.append(w @ np.array(r["risk"]))
        back.append(w @ np.array(r["backed"]))
    return dict(
        n=len(vals),
        bounds=np.mean(vals, axis=0).tolist(),
        math_n=len(math),
        errors=float(sum(math)),
        risk=float(sum(risk)),
        backed=float(sum(back)),
    )


def pair(rows, A, B, idx):
    diffs = []
    qids = []
    for i, w in zip(idx, A - B, strict=True):
        v = np.array([t[4] if t else np.nan for t in rows[i]["scores"]])
        diffs.append(
            [
                np.sum(
                    np.nan_to_num(v) * w
                    + np.isnan(v) * np.where(w > 0, w * t, w * (6 - t))
                )
                for t in [1, 5]
            ]
        )
        qids.append(rows[i]["q"])
    keys, q = np.unique(qids, return_inverse=True)
    l = len(keys)
    sums = np.zeros((l, 2))
    np.add.at(sums, q, diffs)
    rng = np.random.default_rng(1216)
    weights = rng.multinomial(l, [1 / l] * l, size=10000)
    z = weights @ sums / (weights @ np.bincount(q))[:, None]
    return dict(
        questions=l,
        bounds=np.mean(diffs, axis=0).tolist(),
        ci=[float(np.quantile(z[:, 0], 0.025)), float(np.quantile(z[:, 1], 0.975))],
    )


def refcheck(root, out, rows):
    f = root / "ref01"
    meta = load(f / "meta.json")
    assert (
        meta["locked"] == sha(root / "score01/summary.json")
        and sha(f / "references.npy") == meta["sha"]
    )
    ref = np.load(f / "references.npy").astype(float)
    raw, lookup = load_data(OLD / "encode01")
    emb = raw[420:]
    assert [r["id"] for r in emb] == meta["ids"] == [r["id"] for r in rows]
    x = np.array([[lookup[t] for t in r["texts"]] for r in emb], float)
    ips = x @ ref.T
    I = np.eye(6)
    choices = []
    for i, r in enumerate(rows):
        own = ips[i, :, i]
        b = r["pick"]["consensus"]
        obj = dict(
            i=i + 1,
            id=r["id"],
            q=r["q"],
            own=own.tolist(),
            base=b,
            oracle=int(own.argmax()),
        )
        for mode in ["same", "strategy"]:
            ids = [
                j
                for j, t in enumerate(rows)
                if i != j
                and t["q"] == r["q"]
                and (mode == "same" or emb[i]["strategy"] == emb[j]["strategy"])
            ]
            if not ids:
                continue
            vals = ips[i][:, ids]
            z = vals.mean(1)
            change = np.minimum(own - own[b], z - z[b])
            obj[mode] = dict(
                peers=ids,
                scores=z.tolist(),
                avg=int(z.argmax()),
                each=vals.argmax(0).tolist(),
                dual=int(change.argmax()) if change.max() > 1e-10 else b,
            )
        choices.append(obj)
    write(out / "posthoc.jsonl", choices)
    result = {}
    for mode in ["all", "same", "strategy"]:
        ids = [i for i, r in enumerate(choices) if mode == "all" or mode in r]
        e = [choices[i] for i in ids]
        arms = {
            "own": I[[v["oracle"] for v in e]],
            "consensus": I[[v["base"] for v in e]],
            "live": I[[rows[i]["pick"]["live3"] for i in ids]],
            "joint": np.tile(I[0], (len(ids), 1)),
        }
        if mode != "all":
            arms.update(
                peer=I[[v[mode]["avg"] for v in e]],
                dual=I[[v[mode]["dual"] for v in e]],
                other=np.stack([I[v[mode]["each"]].mean(0) for v in e]),
            )
        result[mode] = dict(
            arms={k: summary(rows, w, ids) for k, w in arms.items()},
            contrasts={
                a + "-" + b: pair(rows, w, y, ids)
                for a, w in arms.items()
                for b, y in arms.items()
                if a in ["own", "dual"] and a != b
            },
        )
    return result


def run(out):
    out.mkdir()
    root = out.parent
    f = root / "null02"
    for k, v in load(f / "lock.json").items():
        assert sha(Path(k)) == v
    nulls = read(f / "null.jsonl")
    R = [read(root / "score01" / (str(k) + ".jsonl")) for k in SEEDS]
    rows = R[0]
    for u in R:
        assert all(
            r["id"] == s["id"] and r["scores"] == s["scores"]
            for r, s in zip(u, rows, strict=True)
        )
    I = np.eye(6)
    idx = list(range(140))
    dist = {
        k: I[[[r["pick"][k] for r in v] for v in R]].mean(0) for k in rows[0]["pick"]
    }
    cases = {}
    for kind in ["real", "preference", "order", "wide"]:
        subset = [r for r in nulls if r["kind"] == kind]
        W = [I[[r[n + "_pick"] for r in subset]] for n in ("live", "fixed")]
        if kind == "real":
            for w, n in zip(W, ("live", "fixed")):
                assert np.array_equal(
                    w.argmax(2), [[r["pick"]["axis_" + n] for r in v] for v in R]
                )
        cases[kind] = pair(rows, W[0].mean(0), W[1].mean(0), idx)
    results = dict(
        arms={k: summary(rows, w, idx) for k, w in dist.items()},
        contrasts={
            a + "-" + b: pair(rows, dist[a], dist[b], idx)
            for a, b in [
                ("live3", "fixed3"),
                ("axis_live", "axis_fixed"),
                ("without_live", "without_fixed"),
                ("balance_live", "balance_fixed"),
                ("live3", "balance_fixed"),
                ("live3", "consensus"),
                ("live3", "joint42"),
                ("live3", "kernel"),
                ("live3", "strong_fixed"),
                ("live3", "own3"),
                ("live3", "wrong3"),
                ("live3", "random3"),
                ("kept", "consensus"),
            ]
        },
        null=cases,
        reference=refcheck(root, out, rows),
    )
    dump(out / "summary.json", results)
    print("null", cases)
    for key, u in results["reference"].items():
        print(
            key,
            {
                k: (v["n"], np.round(v["bounds"], 3).tolist(), v["errors"])
                for k, v in u["arms"].items()
            },
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
