"""A candidate is the unchanged start of the original draft. No added text."""

from .pack import LAB, digest, rows, salt
import re
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.feature_extraction import DictVectorizer


def read_tags(pack, k):
    f = pack / (k + ".jsonl")
    h, *ls = (LAB / (k + ".txt")).read_text("utf8").splitlines()
    assert h == digest(f)
    data = rows(f)
    for i, (r, s) in enumerate(zip(data, ls, strict=True)):
        j, z = s.split()
        p, e, d = map(lambda x: int(x, 36), z)
        assert int(j) == i and max(p, e, d) <= len(r["ends"]) and (not e or p < e), (
            i,
            z,
        )
        r.update(p=p, e=e, d=d)
    return data


def outcome(r, b):
    p, e, d = [r[k] and b >= r[k] for k in ("p", "e", "d")]
    return dict(
        ok=int(p and not e and not d),
        err=int(bool(e)),
        use=int(p and not e),
        leak=int(bool(d)),
        empty=int(not e and not p),
    )


def options(r):
    t = r["t"]
    ans = []
    for b, h in enumerate(r["ends"][:-1], 1):
        s = t[:h]
        if any(
            s.count(l) != s.count(g)
            for l, g in [("(", ")"), ("[", "]"), ("【", "】"), ("「", "」")]
        ):
            continue
        if s.count("**") % 2 or s.count("$") % 2 or s.count("‘") != s.count("’"):
            continue
        if (
            s[-1] in "；;"
            or re.search(r"[-×+÷]\s*[?？]$", s)
            or t[h:].lstrip().startswith(("=", "＝"))
        ):
            continue
        if s[-1] not in "。！？!?”’）)" and not re.search(r"[=＝].+[0-9a-zA-Z□°]$", s):
            continue
        ans.append(b)
    return ans + [len(r["ends"])]


def cut(r, b):
    return r["t"][: r["ends"][b - 1]]


def asks(t):
    return bool(re.search(r"[?？][”’）]*$", t.rstrip()))


def simple(r):
    B = options(r)
    f = len(r["ends"])
    s = {b: cut(r, b) for b in B}
    picks = dict(full=f, first=B[0], question=next((b for b in B if asks(s[b])), f))
    for a in (2, 3, 4, 5, 6):
        picks["step" + str(a)] = next((b for b in B if b >= a), f)
    for a in (50, 70, 90, 110, 130, 150):
        picks["char" + str(a)] = next((b for b in B if len(s[b]) >= a), f)
        picks["ask" + str(a)] = next((b for b in B if len(s[b]) >= a and asks(s[b])), f)
    for z in (0.35, 0.5, 0.65, 0.8):
        picks["part" + str(z)] = min(B, key=lambda b: abs(len(s[b]) - z * len(r["t"])))
    return picks


def descriptor(r, b, mode):
    a = [0] + r["ends"]
    t = r["t"]
    n = len(a) - 1
    j = a[b]
    p = t[:j]
    ratio = j / max(1, len(t))
    f = dict(
        end=float(b == n),
        order=b / 5,
        pos=j / 100,
        ratio=ratio,
        remain=(len(t) - j) / 100,
        pos2=(j / 100) ** 2,
        ratio2=ratio**2,
        early=float(b <= 2),
    )
    for k, z in (("step", min(b, 9)), ("ratio", int(ratio * 5)), ("pos", j // 25)):
        f[k + str(z)] = 1.0
    if mode == "length":
        return f
    bins = {
        "constant": r"\d",
        "math": r"算|[+\-÷×=]|加|减|乘|除|几倍|多少|几份|几种|几度",
        "hint": r"告诉|试|动手|写|找|画|动笔|想|列|观察",
        "link": r"这样|所以|最后|接下来|然后|再|算出|就能|既然|结果",
        "rel": r"倍|等于|关系|应该|几|第|公式|如果|那么|可以|就是",
        "question": r"[？?]",
        "cite": r"\[\d+\]",
        "op": r"[+÷×=−-]",
        "eq": r"[=＝]",
        "list": r"步|[1-9][.、]",
    }
    s = t[a[b - 1] : j]
    f["ask"] = float(asks(p))
    for tag, seg in [
        ("seen", p),
        ("here", s),
        ("next", t[j : a[min(n, b + 1)]]),
        ("rest", t[j:]),
    ]:
        seg = re.sub(r"\s+", "", seg)
        for name, pat in bins.items():
            c = len(re.findall(pat, seg))
            if c:
                f[tag + name] = 1.0
                f[tag + name + "count"] = min(c, 6) / 3.0
        if tag in ("here", "next"):
            norm = re.sub(r"\d+", "#", seg)
            for i in range(len(norm) - 1):
                f[tag + "gram" + norm[i : i + 2]] = 0.25
    return f


def make(r, mode="full", labeled=False):
    B = options(r)
    x = dict(B=B, F=[descriptor(r, b, mode) for b in B], i=r["i"], q=r["q"])
    if labeled:
        x["y"] = np.array([outcome(r, b)["ok"] for b in B], bool)
    return x


def choose(x, m):
    if m is None:
        return len(x["B"]) - 1
    w = m["w"]
    scores = [sum(w.get(k, 0) * v for k, v in f.items()) for f in x["F"]]
    return len(scores) - 1 - int(np.argmax(scores[::-1]))


def objective(w, X, weight):
    d = X @ w
    return float(np.logaddexp(0, -d) @ weight + 0.5 * (w @ w)), np.asarray(
        w - X.T @ (weight * expit(-d))
    )


def fit(pool, perm=None):
    pairs = []
    weights = []
    for x in pool:
        y = x["y"]
        if perm is not None:
            y = np.random.default_rng(int(salt(perm, x["i"])[:8], 16)).permutation(y)
        A = np.where(y)[0]
        B = np.where(~y)[0]
        assert len(A) * len(B) > 0
        for a in A:
            for b in B:
                pairs.extend((x["F"][a], x["F"][b]))
                weights.append(1 / (len(A) * len(B)))
    V = DictVectorizer()
    M = V.fit_transform(pairs)
    X = M[::2] - M[1::2]
    w = np.zeros(X.shape[1])
    W = np.array(weights)
    assert abs(W.sum() - len(pool)) < 1e-10
    args = (X, W)
    start, g = objective(w, *args)
    norm = float(np.linalg.norm(g))
    assert norm > 0
    step = g / norm * 1e-6
    check = (objective(step, *args)[0] - objective(-step, *args)[0]) / 2e-6
    assert abs(check - norm) < 1e-6
    z = minimize(
        objective,
        w,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options=dict(gtol=1e-9, ftol=1e-14),
    )
    assert z.success and z.fun < start
    return dict(
        w=dict(zip(V.get_feature_names_out().tolist(), z.x.tolist())),
        log=dict(
            n=len(pool),
            pairs=len(weights),
            norm=norm,
            check=check,
            before=start,
            after=float(z.fun),
            delta=float(np.linalg.norm(z.x)),
            steps=z.nit,
            grad=float(np.linalg.norm(z.jac)),
        ),
    )
