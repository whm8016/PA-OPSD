"""Order-standardized effects, paired before any averaging or bootstrap."""

import math
from pathlib import Path
from statistics import mean

from ..tutor_harness20.__main__ import log
from ..tutor_prune20 import ARMS, CONTRASTS, d
from ..tutor_prune20.audit import collect as normal_collect
from ..tutor_prune20.audit import estimate, groups
from .audit import collect as reverse_collect
from .design import reverse_row


def load(job, reverse):
    meta = d.read(job / "verified.json")
    assert meta["passed"] and not meta["smoke"] and meta["n"] == 128
    assert meta["steps"] == meta["api"] == 0 and meta["teacher"] == d.BASE
    assert meta["kind"] == "probe" and meta["treatment"] == (
        "reversed" if reverse else "prune"
    )
    assert meta["sha"] == d.sha(job / "result/scores.jsonl")
    assert meta["panel"] == d.sha(job / "panel.jsonl") and meta["plan"] == d.sha(
        job / "plan.json"
    )
    cfg = d.read(job / "plan.json")
    assert cfg["primary"] == ["Wm", "Rm"] and cfg["conditions"] == list(ARMS)
    panel = d.rows(job / "panel.jsonl")
    reader = reverse_collect if reverse else normal_collect
    material, n = reader(panel, d.rows(job / "result/scores.jsonl"))
    assert n == meta["prefixes"] and material == d.rows(job / "paired.jsonl")
    return panel, material, meta, cfg


def combine_pair(f, r):
    assert set(f) == set(r)
    for k in f.keys() - {"records", "values"}:
        assert f[k] == r[k], k
    assert f["records"].keys() == r["records"].keys()
    n = len(f["records"])
    for q, m in f["records"].items():
        assert r["records"][q] == dict(m, position=n + 1 - m["position"])
    assert f["values"]["public"] == r["values"]["public"]
    if n == 1:
        assert f["values"] == r["values"]
    merged = {}
    shift = {}
    for a in ARMS:
        y = f["values"][a]
        z = r["values"][a]
        assert y.keys() == z.keys()
        merged[a] = {k: (y[k] + z[k]) / 2 for k in y}
        shift[a] = {k: z[k] - y[k] for k in y}
    return dict(f, values=merged), dict(f, values=shift)


def contrasts(data):
    subsets = {k: g for k, g in groups(data).items() if g}
    return {
        a + "_vs_" + b: {key: estimate(g, a, b) for key, g in subsets.items()}
        for a, b in CONTRASTS
    }


def summarize(forward, reverse, averaged, shift):
    assert len(forward) == len(reverse) == len(averaged) == len(shift) == 128
    result = {"average": contrasts(averaged), "interaction": contrasts(shift)}
    # Recompute principal and diagnostic order-specific contrasts from signed receipts.
    for tag, items in (("forward", forward), ("reverse", reverse)):
        result[tag] = contrasts(items)
    for compare, view in result["average"].items():
        for name, row in view.items():
            for basis in ("mean", "person_mean"):
                x = result["forward"][compare][name][basis]
                y = result["reverse"][compare][name][basis]
                movement = result["interaction"][compare][name][basis]
                for k, z in row[basis].items():
                    assert math.isclose(z, (x[k] + y[k]) / 2, abs_tol=1e-10)
                    assert math.isclose(movement[k], y[k] - x[k], abs_tol=1e-10)
    delta = lambda t: t["mean"]["digit"]
    main = {tag: delta(view["Wm_vs_Rm"]["all"]) for tag, view in result.items()}
    return {
        "estimand": "average/Wm_vs_Rm/all/mean/digit",
        "n": len(averaged),
        "questions": len({x["q"] for x in averaged}),
        "clusters": len({x["cluster"] for x in averaged}),
        "main": main,
        "order": result,
        "notes": "Average each original and reversed effect within person first. Interaction is reversed minus original. "
        "Use original recorded evidence status in both orders. Question means and person means separately. "
        "Confidence intervals use the same cluster bootstrap, not averages of interval endpoints. "
        "Averaging two orders balances mirror positions but does not remove time/age or content confounds.",
    }


def combine(dest, normal, reverse):
    dest.mkdir(parents=True, exist_ok=False)
    log(dest, "join_start", normal=str(normal), reverse=str(reverse))
    p, f, m, c = load(normal, False)
    q, r, n, e = load(reverse, True)
    assert (
        c["code"] == e["original_code"]
        and c["sources"] == e["sources"]
        and c["fit_ids"] == e["fit_ids"]
    )
    assert [reverse_row(x) for x in p] == q
    av = []
    ux = []
    for a, b in zip(f, r, strict=True):
        avg, ix = combine_pair(a, b)
        av.append(avg)
        ux.append(ix)
    pos = []
    for x, y in zip(av, r, strict=True):
        if not x["match"]["count"]:
            continue
        num = len(x["records"])
        means = [
            mean(
                (x["records"][q]["position"] + y["records"][q]["position"]) / 2
                for q in x["removed"][arm]
            )
            for arm in ("Wm", "Rm")
        ]
        assert means[0] == means[1] == (num + 1) / 2
        pos.append(means[0])
    assert len(pos) == 93
    d.dump(
        dest / "plan.json",
        {
            "date_source": "post-D pre-reversal design",
            "normal": str(normal),
            "reverse": str(reverse),
            "normal_scores": m["sha"],
            "reverse_scores": n["sha"],
            "normal_panel": m["panel"],
            "reverse_panel": n["panel"],
            "primary": "person-wise average of Wm minus Rm, then mean within qid, then across qids",
            "interaction": "reverse - forward paired effect",
            "seed": 42,
            "bootstrap": 5000,
            "assignment": "repeated measures",
        },
    )
    d.lines(dest / "average.jsonl", av)
    d.lines(dest / "interaction.jsonl", ux)
    out = summarize(f, r, av, ux)
    d.dump(dest / "paired.json", out)
    record = {
        "passed": True,
        "steps": 0,
        "api": 0,
        "n": 128,
        "pairs": 93,
        "source": d.sha(Path(__file__)),
        "main": out["main"],
        "files": {p.name: d.sha(p) for p in dest.iterdir() if p.name != "status.jsonl"},
    }
    d.dump(dest / "verified.json", record)
    log(dest, "joined", n=128)
    print(record, flush=True)
