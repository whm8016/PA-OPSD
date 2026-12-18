"""Only replay scores from identical drafts after both locks have been checked."""

from collections import Counter
from pathlib import Path
import sys
import numpy as np
from .policy import ROOT, NAMES, SEEDS, PACK, OLD, sha, read, write, load, dump
from ..study_cards.lesson_rank.evaluate import bind
from ..study_cards.harness.cross_scores import vector, exact

MATH = ROOT / "math_content_20261216_r1/panel01/responses.jsonl"


def bounds(grades):
    return np.stack([np.nan_to_num(grades, nan=k) for k in (1.0, 5.0)], axis=-1)


def contrast(rows, q, weights, a, b):
    # Missing identical outputs cancel. Distinct texts within each student's six replies were checked.
    diff = []
    d = []
    raw = []
    for r in rows:
        x, y = r["pick"][a], r["pick"][b]
        l, h = [r["scores"][j] for j in (x, y)]
        if l and h:
            raw.append(l[4] - h[4])
            diff.append([raw[-1]] * 2)
            d.append((r["q"], raw[-1]))
        elif x == y:
            diff.append([0.0, 0.0])
        else:
            diff.append(
                [
                    (l[4] if l else 1) - (h[4] if h else 5),
                    (l[4] if l else 5) - (h[4] if h else 1),
                ]
            )
    x = np.asarray(diff)
    total = np.zeros((92, 2))
    np.add.at(total, q, x)
    z = (weights @ total) / (weights @ np.bincount(q))[:, None]

    def interval(alpha):
        return [
            float(np.quantile(z[:, 0], alpha / 2)),
            float(np.quantile(z[:, 1], 1 - alpha / 2)),
        ]

    agg = Counter()
    for k, v in d:
        agg[k] += round(v * 4)
    return dict(
        bounds=x.mean(0).tolist(),
        ci975=interval(0.025),
        ci95=interval(0.05),
        same=sum(r["pick"][a] == r["pick"][b] for r in rows),
        paired=len(raw),
        mean=float(np.mean(raw)),
        p_complete=exact(agg.values()),
        win=sum(v > 0 for v in raw),
        tie=raw.count(0),
        lose=sum(v < 0 for v in raw),
    )


def grade(rows, k):
    s = []
    m = Counter()
    risk = 0
    backed = 0
    for r in rows:
        i = r["pick"][k]
        s.append(r["scores"][i] or [np.nan] * 6)
        risk += r["risk"][i]
        backed += r["backed"][i]
        if r["math"][i]:
            m[r["math"][i]] += 1
    assert sum(m.values()) == 36
    s = np.asarray(s)
    return dict(
        n=int(np.isfinite(s[:, 4]).sum()),
        bounds=bounds(s).mean(0).tolist(),
        math=dict(m),
        risk=risk,
        backed=backed,
    )


def run(out):
    root = out.parent
    out.mkdir()
    for name in ["train02", "match01"]:
        for f, v in load(root / name / "lock.json").items():
            assert sha(Path(f)) == v
    pub = read(PACK / "public.jsonl")
    assert all(len(set(r["texts"])) == 6 for r in pub)
    f = OLD / "freeze01/choices.jsonl"
    assert load(OLD / "freeze01/lock.json")["choices"] == sha(f)
    baseline = read(f)
    cache, metadata = bind(pub, load(PACK / "manifest.json"))
    metadata["math_source"] = sha(MATH)
    math = {(r["id"], r["arm"]): r for r in read(MATH) if r["arm"] in NAMES}
    assert len(math) == 216
    dump(out / "receipts.json", metadata)
    table = {}
    for seed in SEEDS:
        rows = []
        orig = read(root / "train02" / (str(seed) + ".jsonl"))
        comp = read(root / "match01" / (str(seed) + ".jsonl"))
        for i, (public, r, extra, old) in enumerate(
            zip(pub, orig, comp, baseline, strict=True)
        ):
            u = r["id"]
            assert public["id"] == u == extra["id"] == old["id"]
            assert (
                r["q"] == old["qid"]
                and r["content"] == public["texts"][r["pick"]["live3"]]
            )
            r["pick"].update(extra["pick"], joint42=0, kernel=old["selection"]["main"])
            assert public["texts"][r["pick"]["kernel"]] == old["content"]
            scores = []
            marks = []
            for j, name in enumerate(NAMES):
                v = vector(cache[name].get(u))
                scores.append(v.tolist() if v is not None else None)
                item = math.get((u, name))
                if item:
                    assert item["text"] == public["texts"][j] and item["qid"] == r["q"]
                marks.append(item["flag"] if item else None)
            rows.append(dict(**r, i=i + 1, scores=scores, math=marks))
        write(out / (str(seed) + ".jsonl"), rows)
        _, q = np.unique([r["q"] for r in rows], return_inverse=True)
        assert len(rows) == 140 and len(np.unique(q)) == 92
        weights = np.random.default_rng(1216).multinomial(92, [1 / 92] * 92, size=10000)
        table[seed] = dict(arms={k: grade(rows, k) for k in rows[0]["pick"]}, pairs={})
        for a in [
            "live3",
            "kept",
            "balance_live",
            "axis_live",
            "without_live",
            "strong_fixed",
            "balance_fixed",
        ]:
            for b in [
                "fixed3",
                "joint42",
                "kernel",
                "consensus",
                "all_own",
                "balance_fixed",
                "strong_fixed",
                "axis_fixed",
                "without_fixed",
                "own3",
                "wrong3",
                "random3",
            ]:
                if a != b:
                    table[seed]["pairs"][a + "-" + b] = contrast(rows, q, weights, a, b)
        print(
            seed,
            {
                k: np.round(table[seed]["arms"][k]["bounds"][4], 4).tolist()
                for k in ["live3", "fixed3", "balance_fixed", "joint42"]
            },
        )
    dump(out / "summary.json", table)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
