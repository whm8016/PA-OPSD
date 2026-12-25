"""Offline matched review of archived runs. No imports from trainers or APIs."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np

BASE = Path("outputs/pa_opsd")
O = BASE / "pi_trial22_20261222_r1"
D = BASE / "live_harness_20261222_r1"
FIELDS = ["历史", "策略", "连贯", "易懂", "四维"]


def rows(path, key="id"):
    data = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    result = {x[key]: x for x in data}
    assert len(result) == len(data)
    return result


def review():
    prev = rows(D / "train02_retain_formal/result/rollouts.jsonl")
    fit = rows(O / "probe02/fit.jsonl")
    dev = rows(O / "probe02/dev.jsonl")
    assert len(prev) == 420 and len(fit) == 128 and len(dev) == 140
    assert fit.keys() <= prev.keys() and not prev.keys() & dev.keys()
    path = BASE / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle/gold.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "9bcc08c3085372c139f58184d79e2d440e9f62220df8ff5393edbf1e39151e50"
    gold = rows(path, "_key")
    match = {k: (gold[k]["diagnosis"] == v["prediction"]) for k, v in dev.items()}
    assert sum(match.values()) == 81
    with (O / "nightReport01/首答与评分.csv").open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    report = json.loads((O / "morning02/verified.json").read_text("utf8"))
    arms = {}
    stats = {}
    for arm in "SABCDEF":
        subset = [r for r in data if r["组别"] == arm]
        rs = {r["样本"]: r for r in subset}
        assert len(subset) == 140 and rs.keys() == dev.keys()
        assert all(mean(float(r[f]) for f in FIELDS[:4]) == float(r["四维"]) for r in subset)
        assert abs(mean(float(r["四维"]) for r in subset) - report["runs"][arm]["mean"]) < 1e-8
        arms[arm] = rs
        stats[arm] = dict(tokens=mean(int(r["词元"]) for r in subset),
                          old_start=sum(r["首答"].startswith("小同学，之前") for r in subset),
                          hit192=sum(int(r["词元"]) == 192 for r in subset))
    groups = {}
    for label, ids in [("all", list(dev)), ("correct", [k for k in dev if match[k]]),
                       ("incorrect", [k for k in dev if not match[k]])]:
        groups[label] = {"n": len(ids)}
        for a, rs in arms.items():
            groups[label][a] = {f: mean(float(rs[k][f]) for k in ids) for f in FIELDS}
    src = {a: rows(O / f"queue01_{a}_fit/result/rollouts.jsonl") for a in "ABC"}
    first = src["A"]
    for a, traces in src.items():
        assert traces.keys() == fit.keys()
        for k, r in traces.items():
            assert r["gold"] == first[k]["gold"] and r["prompt"] == first[k]["prompt"]
    overlap = dict(same_input=sum(prev[k]["prompt"] == r["prompt"] for k, r in first.items()),
                   same_target=sum(prev[k]["tokens"] == first[k]["gold"] for k in fit),
                   old_start=sum(prev[k]["response"].startswith("小同学，之前") for k in fit),
                   new_start=sum(fit[k]["content"].startswith("小同学，之前") for k in fit),
                   new_over192=sum(len(r["gold"]) > 192 for r in first.values()),
                   old_tokens=sum(len(prev[k]["tokens"]) for k in fit),
                   new_tokens=sum(len(r["gold"]) for r in first.values()))
    grad = {}
    for a in "BC":
        g = [r["kl_gradient"] for r in src[a].values()]
        grad[a] = {}
        for n in (8, 32):
            grad[a][n] = dict(token_share=sum(len(x[:n]) for x in g)/sum(map(len, g)),
                              squared_logit_grad_share=sum(v*v for x in g for v in x[:n])/sum(v*v for x in g for v in x))
    q = [arms["A"][k]["当前题"] for k in dev]
    assert len(set(q)) == 92
    assert all([rs[k]["当前题"] for k in dev] == q for rs in arms.values())
    _, idx = np.unique(q, return_inverse=True)
    weights = np.random.default_rng(42).multinomial(92, np.ones(92)/92, size=20000)
    hit = np.array(list(match.values()))
    def bootstrap(values, mask):
        num = weights @ np.bincount(idx, weights=values*mask)
        den = weights @ np.bincount(idx, weights=mask.astype(float))
        assert np.all(den > 0)
        return num / den
    def interval(v):
        return np.quantile(v, [.025,.975]).tolist()
    ci = {}
    for a, b in ["AS", "CA", "CB"]:
        delta = np.array([float(arms[a][k]["四维"])-float(arms[b][k]["四维"]) for k in dev])
        yes, no = bootstrap(delta,hit), bootstrap(delta,~hit)
        ci[a+b] = dict(correct=interval(yes), incorrect=interval(no), difference=interval(yes-no))
    return dict(overlap=overlap, stats=stats, groups=groups, grad=grad, ci=ci)


if __name__ == "__main__":
    out = O / sys.argv[1]
    out.mkdir()
    obj = review()
    (out / "summary.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2), "utf8")
    print(obj)
