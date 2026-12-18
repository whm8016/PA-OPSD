"""Abstract away literal exercise numbers. Each score needs only this learner's stem and proposed operation."""

import re
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from scipy.optimize import minimize
from scipy.special import expit

OPS = re.compile(r"([0-9]+)([-+*/])([0-9]+)")
N = re.compile(r"\d+")


def clean(text):
    text = re.split(r"(?:(?:^|\s)A\s*[:：])", text, maxsplit=1)[0]
    text = re.sub(r"^(?:单选|填空|解答)\s*[:：]", "", text)
    text = re.sub(r"[（(]\d+[)）]", "", text)
    return re.sub(r"[\s$\u200d]+", "", text)


def words(stem, x):
    # Keep every occurrence instead of assuming the first represents the role.
    occurs = list(N.finditer(stem))
    ix = [j for j, v in enumerate(occurs) if int(v[0]) == x]
    basic = ["in" if ix else "out"]
    if x in [0, 1, 2, 10]:
        basic.append("constant" + str(x))
    local = []
    for j in ix:
        basic.append(f"pos{j}")
        if j + 1 == len(occurs):
            basic.append("end")
        v = occurs[j]
        left = N.sub("#", stem[: v.start()])
        right = N.sub("#", stem[v.end() :])
        for n in (1, 2, 3, 4):
            if len(left) >= n:
                local.append("before" + left[-n:])
            if len(right) >= n:
                local.append("after" + right[:n])
        # Generic language of equations, independent of any mathematical family.
        left = re.sub(r"(?:为|是|等于|有|共有|达到|得|了|的|为数)$", "", left)
        z = re.search(r"[\u4e00-\u9fff]+$", left)
        if z:
            for n in [1, 2, 3]:
                if len(z[0]) >= n:
                    local.append("noun" + z[0][-n:])
    return sorted(set(basic)), sorted(set(local))


def describe(text, key, mode="full"):
    stem = clean(text)
    a, s, b = OPS.fullmatch(key).groups()
    a, b = int(a), int(b)
    f = {"op=" + s: 1.0}
    if mode == "op":
        return f
    rel = "same" if a == b else ("small" if a < b else "large")
    arithmetic = [
        rel,
        "integer" + str(bool(b and a % b == 0)) if s == "/" else "nondiv",
    ]
    for z in arithmetic:
        f["ar/" + z] = 0.7
        f["ar/" + s + "/" + z] = 0.7
    pair = [words(stem, n) for n in [a, b]]
    for slot, (base, ctx) in enumerate(pair):
        pos = "any" if s in ("+", "*") else str(slot)
        for v in base:
            f["arg/" + pos + "/" + v] = 1.0
            f["bind/" + s + "/" + pos + "/" + v] = 1.0
        if mode == "full":
            for v in ctx:
                f["text/" + pos + "/" + v] = 0.45
                f["link/" + s + "/" + pos + "/" + v] = 0.85
    for left in pair[0][0]:
        for right in pair[1][0]:
            k = sorted([left, right]) if s in ("+", "*") else [left, right]
            f["binding/" + s + "/" + ",".join(k)] = 0.8
    return f


def design(records, mode, V=None):
    rows = [describe(t["stem"], t["key"], mode) for t in records]
    if V is None:
        V = DictVectorizer().fit(rows)
    return V, V.transform(rows).tocsr()


def objective(w, X, y, weights):
    # summed logistic loss, normalized for the class ratio; the intercept is unpenalized
    score = X @ w[:-1] + w[-1]
    loss = weights @ (np.logaddexp(score, 0.0) - score * y) + 0.5 * w[:-1] @ w[:-1]
    g = weights * (expit(score) - y)
    return float(loss), np.r_[X.T @ g + w[:-1], g.sum()]


def fit(records, mode):
    y = np.array([t["label"] for t in records])
    counts = np.bincount(y, minlength=2)
    assert all(counts) and len(counts) == 2
    V, X = design(records, mode)
    weights = len(y) / (2 * counts[y])
    w0 = np.zeros(X.shape[1] + 1)
    loss, g = objective(w0, X, y, weights)
    norm = float(np.linalg.norm(g))
    assert norm > 0
    dx = g * (1e-5 / norm)
    numeric = (
        objective(dx, X, y, weights)[0] - objective(-dx, X, y, weights)[0]
    ) / 2e-5
    assert abs(numeric - norm) < 1e-5
    v = minimize(
        objective,
        w0,
        args=(X, y, weights),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-14, "maxiter": 1000},
    )
    assert v.fun < loss and np.linalg.norm(v.jac) < 1e-5
    return dict(
        vocab=V.feature_names_,
        w=v.x.tolist(),
        mode=mode,
        log=dict(
            n=len(y),
            counts=counts.tolist(),
            steps=v.nit,
            weights=float(np.linalg.norm(v.x)),
            gradient=norm,
            check=numeric,
            loss0=loss,
            final=float(v.fun),
            grad_final=float(np.linalg.norm(v.jac)),
        ),
    )


def risk(model, key, text):
    if model is None:
        return 0.0
    x = describe(text, key, model["mode"])
    v = {k: w for k, w in zip(model["vocab"], model["w"][:-1], strict=True)}
    return float(
        expit(sum(val * v.get(k, 0.0) for k, val in x.items()) + model["w"][-1])
    )
