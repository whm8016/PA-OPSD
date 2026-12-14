"""Paired comparisons on locked students, including all zero scores and the actual first-token predictions."""

import json
import sys
from pathlib import Path

import numpy as np
from cases import cases

root = Path("outputs/pa_opsd/skill_evolution_20261213_r1")


def read(p):
    return json.loads(p.read_text("utf8"))


def parse(x, data, reference, field):
    assert len(data) == len(x)
    y = []
    for t, row in zip(data, x, strict=True):
        assert (
            t["id"] == row["id"] and t["g"] == row["g"] and t["a"] == np.argmax(t["p"])
        )
        if reference is not None:
            assert reference.setdefault(t["id"], t["tokens"]) == t["tokens"]
        y.append(t[field] - (32 if field == "raw" else 0))
    return np.array(y)


def clustered(d, cluster):
    uid, idx = np.unique(cluster, return_inverse=True)
    n = len(uid)
    w = np.random.default_rng(12132026).multinomial(n, [1 / n] * n, 10000)
    score = (
        w @ np.bincount(idx.reshape(-1), weights=d) / (w @ np.bincount(idx.reshape(-1)))
    )
    return {
        "diff": float(np.mean(d)),
        "ci": np.quantile(score, [0.025, 0.975]).tolist(),
        "clusters": n,
        "win": int(sum(d > 0)),
        "loss": int(sum(d < 0)),
        "tie": int(sum(d == 0)),
    }


def summarize(dirs, comparisons):
    base = read(root / "data03/final.json")
    xs = [z for r in base for z in cases(r)]
    kc = read(root / "external01.json")
    g = np.array([x["g"] for x in xs])
    label = np.array([x["g"] for x in kc])
    hard = np.array(
        [
            len({z[2] for z, k in zip(x["history"], x["concepts"]) if k == x["skill"]})
            == 2
            for x in kc
        ]
    )
    summary = {}
    public = {}
    score = {}
    for d in dirs:
        for tag, meta in read(root / d / "checkpoints.json").items():
            assert tag not in summary
            y = read(root / d / (tag + ".json"))
            ref = None if tag.startswith("retrieve") else public
            a = parse(xs, y, ref, "a")
            raw = parse(xs, y, ref, "raw")
            hit = (a == g).reshape(-1, 6)
            all6 = hit.all(1)
            s = {
                "sha": meta["sha"],
                "n": len(hit),
                "strict": int(all6.sum()),
                "counts": hit.sum(0).tolist(),
                "unrestricted": int((raw == g).reshape(-1, 6).all(1).sum()),
                "format_failure": int(sum((raw < 0) | (raw > 2))),
                "abstain_wrong": int(sum((a == 2) & (g != 2))),
                "missing_claim": int(sum((a != 2) & (g == 2))),
            }
            score[tag] = {
                "all": all6,
                "natural": hit[:, 0],
                "pair": hit[:, [0, 1]].all(1),
                "conflict": hit[:, [3, 4]].all(1),
                "absent": hit[:, 2],
            }
            if ref is not None:
                k = read(root / d / (tag + "_kc.json"))
                b = parse(kc, k, public, "a")
                rawb = parse(kc, k, public, "raw")
                cm = np.zeros((3, 3), int)
                np.add.at(cm, (label, b), 1)
                s.update(
                    kc=int(sum(b == label)),
                    kc_raw=int(sum(rawb == label)),
                    kc_cm=cm.tolist(),
                    kc_macro_f1=float(
                        (2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
                    ),
                    kc_conflict=int(sum(b[hard] == label[hard])),
                    kc_conflict_n=int(hard.sum()),
                )
                score[tag].update(kc=b == label, kc_conflict=b[hard] == label[hard])
            summary[tag] = s
    groups = {
        "kc": [x["skill"] for x in kc],
        "kc_conflict": [x["skill"] for x, y in zip(kc, hard) if y],
    }
    default = [x["k"] for x in base]
    pairs = {}
    for a, b in comparisons:
        pairs[a + "__" + b] = {}
        for key in score[a].keys() & score[b].keys():
            delta = score[a][key].astype(float) - score[b][key]
            pairs[a + "__" + b][key] = clustered(delta, groups.get(key, default))
    return {"summary": summary, "comparisons": pairs}


if __name__ == "__main__":
    cfg = read(root / sys.argv[1])
    rep = summarize(cfg["dirs"], cfg["pairs"])
    (root / cfg["out"]).write_text(json.dumps(rep, indent=1), encoding="utf8")
    for k, v in rep["summary"].items():
        print(k, v["strict"], v["counts"], v.get("kc"), v.get("kc_conflict"))
