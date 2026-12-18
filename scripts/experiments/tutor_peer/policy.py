"""Training code reads private targets only for the 420 training records."""

from pathlib import Path
import json, sys, hashlib
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from ..study_cards.tutor_vector.encode import prepare
from ..study_cards.tutor_vector.fit import load_data
from ..study_cards.lesson_rank.features import panel
from ..study_cards.lesson_rank.pack import (
    ROOT,
    sha,
    write as write,
    read,
    load,
    NAMES,
    TRAIN,
    FOLDERS,
)

OLD = ROOT / "tutor_vector_20261216_r1"
PACK = ROOT / "lesson_rank_20261216_r1/pack01"
SEEDS = [1216, 42, 314, 2718, 2026]


def dump(p, obj):
    with p.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, allow_nan=False)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def load_all():
    m = load(PACK / "manifest.json")
    assert m["train"] == sha(PACK / "train.jsonl") and m["dev"] == sha(
        PACK / "public.jsonl"
    )
    for src in TRAIN:
        assert sha(src / "rollouts.jsonl") == m["sources"][src.name]["rollouts"]
    for src in FOLDERS:
        assert sha(src / "generate/responses.jsonl") == m["sources"][src.name]["dev"]
    assert m["names"] == NAMES
    emb, L = load_data(OLD / "encode01")
    raw = read(PACK / "train.jsonl") + read(PACK / "public.jsonl")
    assert len(emb) == len(raw) == 560 and m["drafts"] == 2501
    assert len({r["id"].split("||")[0] for r in raw}) == 560
    assert {r["qid"] for r in emb[:420]}.isdisjoint(r["qid"] for r in emb[420:])
    assert all(prepare(r) == t for r, t in zip(raw, emb, strict=True))
    assert all(set(r) == {"id", "texts", "public"} for r in raw[420:])
    return raw, emb, L


def evidence(raw, emb, L):
    def avg(seq):
        return np.mean([L[z] for z in seq], axis=0) if seq else np.zeros(512)

    D = np.stack([L[t] for t in emb["texts"]]).astype(float)
    mean = D.mean(0)
    views = list(panel(raw["public"], raw["texts"]))
    assert len(D) == len(views)
    k = D @ mean
    h = np.stack([L[emb["question"]], avg(emb["good"]), avg(emb["bad"])])
    # Deviations from the student's average response. No model name or index.
    X = np.column_stack([(D - mean) / 0.35, (D @ h.T) / 0.05, k / 0.03])
    X -= X.mean(axis=0)
    risk = [int(bool(v["x"]["hist_wrong"] or v["x"]["hist_off"])) for v in views]
    return dict(
        id=raw["id"],
        q=emb["qid"],
        X=X,
        base=(k - k.mean()) / 0.03,
        risk=risk,
        backed=[int(v["x"]["hist_only"]) for v in views],
        D=D,
    )


def targets(data, emb, L):
    assert len(data) == len(emb) == 420
    groups = defaultdict(list)
    T = []
    for i, r in enumerate(emb):
        groups[r["qid"]].append(i)
        T.append(L[r["target"]].astype(float))
    assert len(groups) == 112
    for i, r in enumerate(data):
        others = [j for j in groups[r["q"]] if i != j]
        r["own"] = r["D"] @ T[i]
        r["peers"] = others
        r["peer"] = r["D"] @ np.mean([T[j] for j in others], axis=0) if others else None
    assert sum(bool(r["peers"]) for r in data) == 374
    return np.stack(T)


def split(data, seed):
    # Greedy normalized fill, question sizes descending, tied by seeded hash.
    groups = defaultdict(list)
    for i, r in enumerate(data):
        groups[r["q"]].append(i)
    parts = [[] for _ in range(6)]
    for q in sorted(groups, key=lambda k: (-len(groups[k]), digest([seed, k]))):
        j = min(
            range(6),
            key=lambda k: (len(parts[k]) / [90, 50][k % 2], digest([seed, q, k])),
        )
        parts[j] += groups[q]
    assert sorted(sum(parts, [])) == list(range(420))
    assert all(set(data[i]["peers"]) <= set(g) for g in parts for i in g)
    return parts


def choice(r, w):
    return int((r["base"] + r["X"] @ w).argmax())


def measure(data, ids, w):
    j = {i: choice(data[i], w) for i in ids}
    return dict(
        n=len(ids),
        paired=sum(data[i]["peer"] is not None for i in ids),
        own=float(np.mean([data[i]["own"][k] for i, k in j.items()])),
        peer=float(
            np.mean(
                [
                    data[i]["peer"][k]
                    for i, k in j.items()
                    if data[i]["peer"] is not None
                ]
            )
        ),
        risk=sum(data[i]["risk"][k] for i, k in j.items()),
    )


def pair(data, i, k, j, margin):
    r = data[i]
    return dict(
        i=i,
        q=r["q"],
        loser=k,
        winner=j,
        priority=float(margin),
        own=float(r["own"][j] - r["own"][k]),
        peer=float(r["peer"][j] - r["peer"][k]),
    )


def find(data, T, ids, w, mode, seed):
    out = []
    rng = np.random.default_rng(seed)
    for i in ids:
        r = data[i]
        if not r["peers"]:
            continue
        k = choice(r, w)
        v = r["own"]
        h = r["peer"]
        if mode == "wrong":
            alt = [l for l in ids if data[l]["q"] != r["q"]]
            h = r["D"] @ T[
                rng.choice(alt, len(r["peers"]), replace=len(alt) < len(r["peers"]))
            ].mean(0)
        if mode == "random":
            k, j = map(int, rng.choice(len(v), 2, replace=False))
            if v[k] > v[j]:
                k, j = j, k
            if v[j] > v[k]:
                out.append(pair(data, i, k, j, rng.random()))
            continue
        gain = v - v[k] if mode == "own" else np.minimum(v - v[k], h - h[k])
        j = int(gain.argmax())
        if gain[j] > 1e-10:
            out.append(pair(data, i, k, j, gain[j]))
    return sorted(out, key=lambda z: (-z["priority"], z["i"]))


def matrices(data, pairs):
    def diff(p, k):
        r = data[p["i"]][k]
        return r[p["winner"]] - r[p["loser"]]

    return tuple(np.stack([diff(p, k) for p in pairs]) for k in ("X", "base"))


def objective(w, X, b):
    d = X @ w + b
    return float(np.logaddexp(0.0, -d).sum() + 0.5 * (w @ w)), w - X.T @ expit(-d)


def fit(data, pairs):
    X, b = matrices(data, pairs)
    w = np.zeros(X.shape[1])
    v, g = objective(w, X, b)
    unit = g / np.linalg.norm(g)
    finite = (objective(unit * 1e-5, X, b)[0] - objective(-unit * 1e-5, X, b)[0]) / 2e-5
    assert abs(finite - np.linalg.norm(g)) < 1e-5
    ans = minimize(
        objective,
        w,
        args=(X, b),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-13, "maxiter": 1000},
    )
    first = float(np.linalg.norm(ans.jac))
    extra = 0
    while np.linalg.norm(ans.jac) >= 1e-5 and extra < 5:
        prob = expit(X @ ans.x + b)
        H = (X.T * (prob * (1 - prob))) @ X + np.eye(len(w))
        delta = np.linalg.solve(H, ans.jac)
        assert np.isfinite(delta).all() and np.linalg.norm(delta) < 0.1
        ans.x -= delta
        ans.fun, ans.jac = objective(ans.x, X, b)
        extra += 1
    assert ans.fun < v and np.linalg.norm(ans.jac) < 1e-5, (
        ans.message,
        ans.fun,
        v,
        first,
    )
    return ans.x, dict(
        n=len(pairs),
        loss0=v,
        grad0=float(np.linalg.norm(g)),
        numeric=finite,
        steps=ans.nit,
        first_grad=first,
        status=str(ans.message),
        polish=extra,
        loss=float(ans.fun),
        grad=float(np.linalg.norm(ans.jac)),
        change=float(np.linalg.norm(ans.x)),
    )


def init():
    raw, emb, L = load_all()
    data = [evidence(r, t, L) for r, t in zip(raw, emb, strict=True)]
    T = targets(data[:420], emb[:420], L)
    return raw, data, T


def smoke(out):
    out.mkdir()
    raw, data, T = init()
    z = np.zeros(516)
    ids = split(data[:420], 1216)[0]
    pairs = find(data, T, ids, z, "live", 1216)[:4]
    assert len(pairs) == 4
    w, meta = fit(data, pairs)
    X, b = matrices(data, pairs)
    np.save(out / "theta.npy", w)
    saved = np.load(out / "theta.npy")
    assert np.array_equal(w, saved)
    assert all("own" not in v and "peer" not in v for v in data[420:])
    info = dict(
        meta=meta,
        pairs=pairs,
        before=b.tolist(),
        after=(X @ w + b).tolist(),
        public=[choice(r, saved) for r in data[420:424]],
        trials=len(ids),
        source=sha(Path(__file__)),
    )
    dump(out / "proof.json", info)
    print(info["meta"], info["before"], info["after"])


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))
