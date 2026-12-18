"""Mine model false alarms within real drafts. No scores or dev labels."""

from pathlib import Path
import sys, re
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from scipy.optimize import minimize
from scipy.special import expit
from .prepare import H, load, dump, rows, write, digest, salt
from ..tutor_handoff.pack import LAB, ends
from ..tutor_handoff.model import read_tags, objective
from ..tutor_handoff.learn import SEEDS


def normalize(t):
    return re.sub(r"\s+", "", re.sub(r"\[\d+\]", "[题]", t))


def numbers(s):
    return set(re.findall(r"\d+(?:\.\d+)?", s))


def ngram(s):
    return {s[i : i + 2] for i in range(len(s) - 1)}


def featurize(r, j, kind):
    if not j:
        return {}
    a = [0] + r["ends"]
    t = r["t"]
    h = a[j]
    start = a[j - 1]
    raw = t[start:h]
    f = {
        "bias": 1.0,
        "pos": j / 6,
        "len": len(raw) / 70,
        "chars": h / 250,
        "fraction": h / len(t),
        "end": float(j == len(a) - 1),
        "idx" + str(min(j, 9)): 1.0,
    }
    if kind == "len":
        return f
    s = normalize(raw)
    p = normalize(t[:start])
    tags = [
        r"比|倍|差|和是|多了|少了|增加|减少",
        r"等于|得到|就是|应该是|说明|只需要|算出|变成",
        r"\d",
        r"[+＋×÷=＝\-*/]",
        r"几个|多少|[?？]",
        r"假设|如果|看作|当成|设为",
        r"每|平均|份|所有|一共",
        r"正好|一定|只有|都|只能|必须|完全",
        r"之前|做过|那道|上次|\[题\]",
    ]
    for k, pat in enumerate(tags):
        f[f"type{k}"] = min(3, len(re.findall(pat, s))) / 2
    n = numbers(s)
    g = ngram(re.sub(r"\d+", "#", s))
    for k in sorted(g):
        f["ng" + k] = 0.26
    for k, w in [("prev", p)] + (
        [("task", normalize(r["stem"]))] if kind == "rich" else []
    ):
        z = numbers(w)
        other = ngram(re.sub(r"\d+", "#", w))
        f[k + "new"] = min(len(n - z), 5) * 0.4
        f[k + "same"] = len(n & z) * 0.35
        f[k + "overlap"] = len(other & g) / max(1, len(g))
        f[k + "all"] = int(bool(n) and n <= z)
        for c in sorted(other & g):
            f[k + "reuse" + c] = 0.4
        for word in [
            "多",
            "少",
            "加",
            "减",
            "乘",
            "除",
            "倍",
            "份",
            "相等",
            "同时",
            "原来",
            "现在",
            "一半",
        ]:
            if word in s:
                f[k + word + str(word in w)] = 0.5
    return f


def pairs(e, n):
    # first error, or sentinel 'no error'. Never use positions after e.
    return list(range(e)) if e else list(range(1, n + 1))


def optimize(X, weight):
    zero = np.zeros(X.shape[1])
    val, g = objective(zero, X, weight)
    n = np.linalg.norm(g)
    step = g / n * 1e-6
    check = (objective(step, X, weight)[0] - objective(-step, X, weight)[0]) / 2e-6
    assert abs(check - n) < 1e-6
    z = minimize(
        objective,
        zero,
        args=(X, weight),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-14, "gtol": 1e-9},
    )
    assert z.success and z.fun < val
    return z.x, dict(
        norm=n,
        numeric=check,
        before=val,
        after=float(z.fun),
        delta=np.linalg.norm(z.x),
        steps=z.nit,
        grad=np.linalg.norm(z.jac),
        comparisons=len(weight),
    )


def fit(x, items, n):
    assert all(a != b for a, b, wt in items)
    a, b, wt = zip(*items)
    assert abs(sum(wt) - n) < 1e-6
    return optimize(x[list(a)] - x[list(b)], np.array(wt))


def rule(r):
    a = [0] + r["ends"]
    return [0.0] + [
        len(
            re.findall(
                r"等于|就是|说明|[=\-×÷+]|倍|多了|少了|加上|减去|应[该当]",
                normalize(r["t"][a[i] : a[i + 1]]),
            )
        )
        - 1.5
        for i in range(len(a) - 1)
    ]


def predict(s):
    assert s[0] == 0.0
    return dict(
        pos=int(np.argmax(s)), risk=float(max(s[1:])), scores=list(map(float, s))
    )


def targets(root):
    raw = rows(H / "pack02/all.jsonl")
    test = [
        {k: r[k] for k in ("arm", "t", "q", "i", "ends", "stem")}
        for r in raw
        if not r["image"]
    ]
    texts = {x["hash"]: x for x in rows(root / "prep01/texts.jsonl")}
    for p in rows(root / "prep01/plan.jsonl"):
        for arm in ("fix", "wording"):
            t = texts[p["actions"][arm]]["content"]
            test.append(
                dict(q=p["q"], i=p["i"], arm=arm, stem=p["stem"], t=t, ends=ends(t))
            )
    return test


def matrix(data, kind, v=None):
    feats = []
    indices = [0]
    for r in data:
        feats.extend(featurize(r, j, kind) for j in range(len(r["ends"]) + 1))
        indices.append(len(feats))
    if v is None:
        v = DictVectorizer()
        v.fit(feats)
    return v, v.transform(feats), indices


def learn(tr, x, ix, name, seed, mode, short=False):
    n = len(tr)
    rng = lambda *a: salt(seed, *a)
    ys = [r["e"] for r in tr]
    choices = [pairs(y, len(r["ends"])) for y, r in zip(ys, tr)]
    if name == "shuffle":
        for i, pool in enumerate(choices):
            # permute the identity of the positive within each allowed set
            arr = [ys[i]] + pool
            arr.sort(key=lambda j: rng("perm", tr[i]["initial_id"], j))
            ys[i], choices[i] = arr[0], arr[1:]

    def batch(sets):
        return [
            (ix[i] + ys[i], ix[i] + j, 1.0 / len(v))
            for i, v in enumerate(sets)
            for j in v
        ]

    history = [[] for i in tr]
    models = {}
    logs = []
    start = None
    all_items = batch(choices)
    if name == "all" or mode == "repeat":
        w, log = fit(x, all_items, n)
        start = x @ w
        models["all"] = w
        logs.append(dict(round=0, loss=log, selected=choices))
        if name == "all":
            return models, logs
    s = start
    for j in range(1, 2 if short else (3 if mode == "repeat" else 4)):
        for i, pool in enumerate(choices):
            rem = (
                pool
                if mode == "repeat"
                else [b for b in pool if b not in history[i][-((j - 1) % len(pool)) :]]
                if (j - 1) % len(pool)
                else pool
            )
            ref = start if name == "fixed" else s

            def key(b):
                score = 0 if ref is None or name == "random" else ref[ix[i] + b]
                return (-score, rng("draw", tr[i]["initial_id"], b, j))

            history[i].append(min(rem, key=key))
        w, log = fit(x, batch(history), n)
        s = x @ w
        if start is None:
            start = s
        logs.append(dict(round=j, loss=log, selected=[b[-1] for b in history]))
        models[str(j)] = w
    return models, logs


def run(out, short):
    out.mkdir()
    root = out.parent
    files = [
        Path(__file__),
        root / "定位约定.md",
        root / "prep01/manifest.json",
        H / "pack02/lock.json",
        LAB / "train.txt",
        Path(__file__).parents[1] / "tutor_handoff/model.py",
    ]
    for f in [files[3]] + ([] if short else [root / "stable_short01/lock.json"]):
        for file, h in load(f).items():
            assert digest(Path(file)) == h
    tr = [
        dict(x, initial_id=j)
        for j, x in enumerate(read_tags(H / "pack02", "train"))
        if j not in (8, 63)
    ]
    if short:
        tr = tr[:5]
    dev = targets(root) if not short else []
    for seed in SEEDS[:1] if short else SEEDS:
        folder = out / str(seed)
        folder.mkdir()
        results = [
            dict(i=r["i"], q=r["q"], arm=r["arm"], pred={"rule": predict(rule(r))})
            for r in dev
        ]
        for kind in ["rich"] if short else ["rich", "len", "no_task"]:
            v, x, ix = matrix(tr, kind)
            if dev:
                _, xt, it = matrix(dev, kind, v)
            arms = (
                ["live"]
                if short or kind != "rich"
                else [
                    "live",
                    "fixed",
                    "random",
                    "shuffle",
                    "all",
                    "repeat_live",
                    "repeat_fixed",
                ]
            )
            for name in arms:
                part = "repeat" if name.startswith("repeat") else "novel"
                m, log = learn(tr, x, ix, name.split("_")[-1], seed, part, short)
                tag = name if kind == "rich" else kind
                if name == "live" and not short:
                    live = m
                if name == "fixed":
                    assert all(np.array_equal(live[j], m[j]) for j in ("1", "2"))
                f = folder / (tag + ".json")
                dump(f, dict(events=log, weights={j: w.tolist() for j, w in m.items()}))
                reload = load(f)
                for j, w in m.items():
                    assert np.array_equal(w, reload["weights"][j])
                    if dev:
                        y = xt @ np.array(reload["weights"][j])
                        for i, r in enumerate(results):
                            r["pred"][tag + j if name != "all" else "all"] = predict(
                                y[it[i] : it[i + 1]]
                            )
                if short or (name == "live" and kind == "rich"):
                    print(seed, tag, log[-1]["loss"])
            if seed == SEEDS[0]:
                dump(
                    out / (kind + "_features.json"), v.get_feature_names_out().tolist()
                )
        if dev:
            write(folder / "pred.jsonl", results)
    dump(
        out / "lock.json",
        {str(f): digest(f) for f in files + sorted(out.rglob("*.json*"))},
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), "short" in sys.argv)
