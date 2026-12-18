"""Three separated discovery and admission cohorts. No evaluation labels or reference replies here."""

from pathlib import Path
from collections import defaultdict, Counter
import sys, hashlib
import numpy as np
from . import features
from .features import clean, fit, risk
from .extract import read, load, dump, write, sha

LAB = Path("data/pa_opsd/tutor_operation_20261216")
SEEDS = [1216, 42, 314, 2718, 2026]


def salt(*v):
    return hashlib.sha256(str(v).encode()).hexdigest()


def labels(root, side):
    rules = {}
    for line in (LAB / (side + ".txt")).read_text("utf8").strip().splitlines():
        q, yes, no, why = line.split("|")
        assert q not in rules and why
        assert not set(yes.split()) & set(no.split())
        rules[q] = (yes.split(), no.split(), why)
    seen = set()
    data = []
    for r in read(root / "raw02" / (side + "_blind.jsonl")):
        y, n, note = rules[r["q"]]
        t = (r["q"], r["key"])
        assert t not in seen
        seen.add(t)
        data.append(
            dict(**r, label=0 if t[1] in y else 1 if t[1] in n else 2, proof=note)
        )
    assert {q for q, k in seen} == set(rules)
    assert {(q, k) for q, (y, n, _) in rules.items() for k in y + n} <= seen
    return data


def buckets(data):
    d = defaultdict(list)
    for t in data:
        d[clean(t["stem"])].append(t)
    return d


def partition(data, seed):
    groups = buckets(data)
    parts = [[] for _ in range(6)]
    for positive in [True, False]:
        pool = [
            q for q, g in groups.items() if any(t["label"] == 1 for t in g) == positive
        ]
        ids = sorted(pool, key=lambda q: salt(seed, q))
        for i, q in enumerate(ids):
            parts[[0, 2, 4, 1, 0, 3, 2, 5, 4][i % 9]].extend(groups[q])
    return parts


def collect(data, model, seed, shuffle=False):
    out = []
    for stem, group in sorted(buckets(data).items()):
        group = sorted(group, key=lambda r: salt(seed, r["q"], r["key"]))
        if shuffle:
            y = np.random.default_rng(int(salt(seed, stem)[:8], 16)).permutation(
                [r["label"] for r in group]
            )
            group = [dict(r, label=int(a)) for r, a in zip(group, y, strict=True)]
        for h in [0, 1]:
            allowed = [r for r in group if r["label"] == h]
            if allowed:
                picked = max(
                    allowed,
                    key=lambda r: (1 - 2 * h) * risk(model, r["key"], r["stem"]),
                )
                out.append(picked)
    return out


def decisions(data, m):
    c = Counter((r["label"], int(risk(m, r["key"], r["stem"]) >= 0.5)) for r in data)
    return dict(tn=c[0, 0], fp=c[0, 1], fn=c[1, 0], tp=c[1, 1])


def loop(data, seed):
    groups = partition(data, seed)
    cur = {k: None for k in ["live", "fixed", "number", "op", "shuffle", "all"]}
    memory = {k: [] for k in cur}
    stages = []
    deployed = None
    kept = 0
    snapshots = {}
    for j in range(3):
        batch, gate = groups[j * 2 : j * 2 + 2]
        event = {}
        for k in cur:
            take = (
                batch
                if k == "all"
                else collect(
                    batch, None if k == "fixed" else cur[k], seed, k == "shuffle"
                )
            )
            memory[k] += take
            m = fit(memory[k], k if k in ("op", "number") else "full")
            snapshots[k + str(j + 1)] = m
            cur[k] = m
            event[k] = dict(
                pairs=[(t["q"], t["key"], t["label"]) for t in take],
                log=m["log"],
                test=decisions(gate, m),
            )
        assert len(set(v["log"]["n"] for k, v in event.items() if k != "all")) == 1
        if j == 0:
            assert cur["live"] == cur["fixed"]
        prior = decisions(gate, deployed)
        new = event["live"]["test"]
        if (
            new["tn"] + new["fp"]
            and new["tp"] > prior["tp"]
            and new["fp"] <= prior["fp"]
        ):
            kept = j + 1
            deployed = cur["live"]
        stages.append(
            dict(
                discovery=sorted({t["q"] for t in batch}),
                check=sorted({t["q"] for t in gate}),
                prior=prior,
                learn=event,
                kept=kept,
            )
        )
    snapshots.update(kept=deployed, supervised=fit(data, "full"))
    return snapshots, stages


def run(out, smoke):
    out.mkdir()
    root = out.parent
    data = labels(root, "learn")
    train = [r for r in data if r["label"] < 2]
    write(out / "learn.jsonl", data)
    inputs = [
        Path(__file__),
        Path(features.__file__),
        root / "训练约定.md",
        root / "raw02/learn_blind.jsonl",
        LAB / "learn.txt",
    ]
    if smoke:
        part = partition(train, 1216)[0]
        take = collect(part, None, 1216)
        short = [v for h in (0, 1) for v in [r for r in take if r["label"] == h][:2]]
        assert len(short) == 4
        m = fit(short, "full")
        dump(out / "theta.json", m)
        reload = load(out / "theta.json")
        assert m == reload
        scores = [risk(reload, t["key"], t["stem"]) for t in short]
        dump(
            out / "proof.json",
            dict(scores=scores, batch=short, files={str(f): sha(f) for f in inputs}),
        )
        print(m["log"], scores)
        return
    for f, v in load(root / "smoke01/proof.json")["files"].items():
        assert sha(Path(f)) == v
    # Score distinct operations appearing in dev. File contains no correctness or grades.
    public = read(root / "raw02/audit_blind.jsonl")
    assert {t["q"] for t in data}.isdisjoint(r["q"] for r in public)
    for seed in SEEDS:
        models, stages = loop(train, seed)
        dest = out / str(seed)
        dest.mkdir()
        dump(dest / "cycles.json", stages)
        dump(dest / "weights.json", models)
        params = load(dest / "weights.json")
        assert models == params
        pred = []
        for r in public:
            a = {k: risk(m, r["key"], r["stem"]) for k, m in params.items()}
            pred.append(dict(q=r["q"], key=r["key"], p=a))
        write(dest / "pred.jsonl", pred)
        print(
            seed,
            [
                (
                    len(t["discovery"]),
                    len(t["check"]),
                    t["kept"],
                    t["learn"]["live"]["log"]["counts"],
                )
                for t in stages
            ],
        )
        inputs.extend(
            [dest / "cycles.json", dest / "weights.json", dest / "pred.jsonl"]
        )
    inputs.append(root / "raw02/audit_blind.jsonl")
    dump(out / "lock.json", {str(f): sha(f) for f in inputs})


if __name__ == "__main__":
    run(Path(sys.argv[1]), len(sys.argv) > 2 and sys.argv[2] == "short")
