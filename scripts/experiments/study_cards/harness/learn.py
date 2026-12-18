"""Two conditional choice distributions and a shared evidence budget."""

import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import router_packet as packet
from .features import fields, mem


# Same bracket/range convention as strict_history_pair_train420_20261210_r2.
def mentioned(text):
    ids = set()
    for m in re.finditer(r"\[\s*(\d+(?:\s*[,，、]\s*\d+)*)\s*\]", text):
        ids.update(re.findall(r"\d+", m[1]))
    for pat in (
        r"\[(\d+)\s*[-–—~至到]\s*(\d+)\]",
        r"\[(\d+)\]\s*[-–—~至到]\s*\[(\d+)\]",
    ):
        for a, b in re.findall(pat, text):
            if 0 <= int(b) - int(a) <= 10:
                ids.update(str(i) for i in range(int(a), int(b) + 1))
    return ids


def targets(r, t):
    citations = mentioned(t)
    return [h["pos"] for h in r["pool"] if h["unique"] and h["q"] in citations]


def matrix(r):
    x = np.array([p["x"] for p in r["pool"]], float).reshape(-1, 18)
    if not len(x):
        return np.empty((0, 26))
    # Contrast a success/failure against alternatives of the same outcome.
    additions = []
    for mask in [np.ones(len(x), bool), x[:, 4] == 1, x[:, 4] == 0]:
        for v in [x[:, 0], x[:, 1]]:
            m = v[mask].max(initial=0)
            additions.append((mask & (v == m) & (v > 0)).astype(float))
    for b in ["bm25", "knowledge_overlap"]:
        additions.append(
            np.array([float(p["pos"] in r["base"][b][:1]) for p in r["pool"]])
        )
    return np.column_stack([x, *additions])


def fit_choice(rows, refs, head, width=26):
    cases = []
    for r, t in zip(rows, refs, strict=True):
        pos = targets(r, t[head])
        if not pos:
            continue
        X = matrix(r)[:, :width]
        y = np.array([int(p["pos"] in pos) for p in r["pool"]], float) / len(pos)
        cases.append((X, y))
    X = np.vstack([x for x, y in cases])
    y = np.concatenate([y for x, y in cases])
    n = np.array([len(x) for x, y in cases])
    start = n.cumsum() - n

    def loss(w):
        v = X @ w
        v -= np.repeat(np.maximum.reduceat(v, start), n)
        p = np.exp(v)
        z = np.add.reduceat(p, start)
        return np.log(z).sum() - y @ v + 0.5 * w @ w, (p / np.repeat(z, n) - y) @ X + w

    res = minimize(
        loss, np.zeros(width), jac=True, method="L-BFGS-B", options={"maxiter": 350}
    )
    if not res.success:
        raise ValueError(res.message)
    return {
        "w": res.x.tolist(),
        "n": len(n),
        "loss": float(res.fun),
        "gradient": float(np.linalg.norm(res.jac)),
        "iterations": res.nit,
    }


def diverse(probs, k=3):
    # Maximise the chance of covering each use under independent inclusion.
    mass = np.ones(len(probs))
    available = np.ones(probs.shape[1], bool)
    order = []
    for _ in range(min(k, len(available))):
        j = int(np.argmax(np.where(available, mass @ probs, -np.inf)))
        order.append(j)
        available[j] = False
        mass *= 1 - probs[:, j]
    return order


def select(row, models):
    pool = row["pool"]
    X = matrix(row)
    take = lambda js: [pool[i]["pos"] for i in js]
    if not pool:
        return {k: [] for k in [*models, "joint", "mean"]}
    ps = {k: softmax(X[:, : len(m["w"])] @ m["w"]) for k, m in models.items()}
    preds = {k: take(np.argsort(-p, kind="stable")[:3]) for k, p in ps.items()}
    both = np.stack([ps["reason"], ps["content"]])
    preds["joint"] = take(diverse(both))
    preds["mean"] = take(np.argsort(-both.mean(0), kind="stable")[:3])
    return preds


def variables(r, cur, history, strict=False):
    now = fields(cur)
    past = [(s, fields(s)) for s in history]
    if strict:
        past = [(s, h) for s, h in past if h["date"] < now["date"]]
    tags = set(now["concepts"])
    stats = packet.tb.offline.history_statistics([s for s, h in past], cur)
    raw = [float(x) if x is not None else -1.0 for x in stats.values()]
    if not strict:
        assert raw == [x if x is not None else -1.0 for x in r["hist"]]
    n, hit, acc, recent, gap, run = raw[3:9]
    core = [
        n,
        hit,
        acc,
        np.floor(gap),
        np.floor(recent),
        run,
        round(acc, 2),
        n - hit,
        int(acc > 0.8 and np.floor(gap) > 4),
        int(acc < 0.5),
        int(acc == 0.5),
    ]
    body = mem.stem(cur)
    text = [
        len(body),
        len(tags),
        int("单选:" in cur),
        int("image_" in cur),
        len(re.findall(r"\d+", cur.split("知识点:")[0])),
    ]
    for pat in [
        *packet.router.qp.TASKS.values(),
        r"小明|小红|同学|学校|买|卖|钱|商店|工人|班|车|每|人|千米|小时|分别|一共",
        r"如果|若|那么|假设|改为|后来|现在|比|扩大|增加|减少",
        r"应用题|计数|排列|组合|行程|模型",
        r"计算|纯粹|运算|求值",
    ]:
        text.append(len(re.findall(pat, body + " " + ",".join(sorted(tags)))))
    # Within-student solved-vs-failed contrast, strictly earlier even in prefix mode.
    z = np.array([p["x"] for p in r["pool"] if p["x"][3]]).reshape(-1, 18)
    e = []
    for ok in (1, 0):
        b = z[z[:, 4] == ok]
        e.extend(b[:, [0, 1, 2, 7, 8, 9, 12, 13, 14, 15]].max(axis=0, initial=0))
        e.extend([len(b), sum(b[:, 0] > 0.5), sum(b[:, 1] > 0.1)])
    d = np.subtract(e[:13], e[13:])
    return core, text, [*e, *d]


def choices(X, y, fit, test):
    core, text, evidence = [np.array(z, float) for z in zip(*X, strict=True)]
    result = {}
    for view, x in [
        ("core", core),
        ("text", np.c_[core, text]),
        ("contrast", np.c_[core, text, evidence]),
    ]:
        for kind, model in [
            (
                "forest",
                ExtraTreesClassifier(
                    n_estimators=180,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
            (
                "boost",
                HistGradientBoostingClassifier(
                    max_iter=60,
                    max_depth=3,
                    min_samples_leaf=12,
                    l2_regularization=2,
                    random_state=42,
                ),
            ),
            (
                "linear",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.1, class_weight="balanced", max_iter=500),
                ),
            ),
        ]:
            model.fit(x[fit], y[fit])
            p = model.predict_proba(x[test])
            assert list(model.classes_) == sorted(set(y[fit]))
            result[view + "_" + kind] = (model, p)
    return result


def gate(probs, core, labels, bias):
    c = np.array(core)
    out = labels[
        (
            probs * np.array([bias if k == "Transfer Deficit" else 1 for k in labels])
        ).argmax(axis=1)
    ].copy()
    out[c[:, 8] > 0] = "Recall Failure"
    out[(c[:, 9] > 0) | (c[:, 0] == 0)] = "Conceptual Gap"
    return out
