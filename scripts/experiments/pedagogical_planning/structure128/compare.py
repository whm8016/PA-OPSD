"""Independent post-aggregation audit and paired cluster bootstrap."""

from collections import Counter
import shutil, sys, traceback
import numpy as np
from .build import ROOT, ARCH, DK, LAST, LABELS, save, load, rows
from .score import unique, metric


def paired(out):
    d = ROOT / "judge01"
    official = load(d / "summary.json")
    plan = load(d / "plan.json")
    assert plan["requests"] == load(ROOT / "plan01/plan.json")["requests"]
    g = unique(ARCH / "gold.jsonl")
    base = unique(DK / "official.metrics.jsonl")
    pred = unique(ROOT / "official01/result/pred.jsonl")
    model = unique(d / "official.metrics.jsonl")
    panel = load(ROOT / "data01/panel.json")["dev"]
    assert (
        set(g) == set(model) == set(base) == set(pred) == set(panel) and len(g) == 140
    )
    meta = {r["id"]: r for r in rows(LAST / "local_only.jsonl") if r["split"] == "dev"}
    groups = sorted({meta[k]["cluster"] for k in panel})
    ix = [groups.index(meta[k]["cluster"]) for k in panel]
    rng = np.random.default_rng(42)
    w = np.vstack(
        [
            np.ones(len(g)),
            rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=10000)[
                :, ix
            ],
        ]
    )
    denom = w.sum(1)
    labels = np.array([g[k]["diagnosis"] for k in panel])

    def stats(x):
        y = np.array([x[k]["diagnosis_pred"] for k in panel])
        assert all(x[k]["diagnosis_gold"] == g[k]["diagnosis"] for k in panel)
        den = np.array([w @ ((labels == z) * 1.0 + (y == z)) for z in LABELS + [""]])
        tp = np.array([w @ ((labels == z) & (y == z)) for z in LABELS + [""]])
        f1 = 2 * tp / np.maximum(1, den)
        semantic = w @ np.array([x[k]["diagnosis_correct"] for k in panel]) / denom
        m = w @ np.array([x[k]["memory_correct"] for k in panel]) / denom[:, None]
        return dict(
            IE=m[:, 0],
            MR=m[:, 1],
            HC=m[:, 2],
            Evidence=m.mean(axis=1),
            Acc=semantic,
            strict=w @ (labels == y) / denom,
            Macro=f1.sum(0) / (den > 0).sum(0),
            four=f1[:4].mean(0),
        )

    u = stats(base)
    v = stats(model)
    assert all(model[k]["diagnosis_pred"] == pred[k]["diagnosis"] for k in panel)
    check = metric(labels.tolist(), [pred[k]["diagnosis"] for k in panel])
    assert abs(check["official_set_f1"] - v["Macro"][0]) < 1.0e-12
    assert abs(official["diagnosis_macro_f1"] - v["Macro"][0]) <= 0.000501
    assert all(
        abs(r["f1"] - check["per_class"][y]["f1"]) < 1.0e-12
        for y, r in official["diagnosis_per_label"].items()
    )
    assert abs(official["memory"]["correct"] - 420 * v["Evidence"][0]) < 1.0e-9
    assert abs(official["diagnosis"]["correct"] - 140 * v["Acc"][0]) < 1.0e-9
    table = {}
    for key in u:
        dist = v[key] - u[key]
        table[key] = dict(
            base=u[key][0],
            model=v[key][0],
            delta=dist[0],
            interval=np.quantile(dist[1:], [0.025, 0.975]).tolist(),
        )
    save(out / "table.json", table)
    claims = ROOT / "attempts"
    usage = Counter()
    status = Counter()
    for i, item in enumerate(plan["requests"]):
        f = claims / f"{i:03}"
        assert load(f.with_suffix(".claim"))["hash"] == item["hash"]
        if f.with_suffix(".json").exists():
            z = load(f.with_suffix(".json"))
            assert z["model"] == plan["model"]
            usage.update(
                {k: v for k, v in (z["usage"] or {}).items() if type(v) is int}
            )
            status[item["task"]] += 1
        else:
            assert f.with_suffix(".failed").exists()
            status["failed_" + item["task"]] += 1
    assert sum(status.values()) == len(list(claims.glob("*.claim"))) <= 700
    pairs = Counter()
    for k in panel:
        for j, (p, q) in enumerate(
            zip(
                [*base[k]["memory_correct"], base[k]["diagnosis_correct"]],
                [*model[k]["memory_correct"], model[k]["diagnosis_correct"]],
                strict=True,
            )
        ):
            pairs[f"{j + 1}_{int(p)}->{int(q)}"] += 1
    t = Counter(
        pred[k]["diagnosis"] for k in panel if g[k]["diagnosis"] == "Transfer Deficit"
    )
    info = dict(
        groups=len(groups),
        usage=usage,
        status=status,
        pairs=pairs,
        transfer=t,
        offline=check,
        api=sum(status.values()),
    )
    save(out / "audit.json", info)
    print(table)
    print(info)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        paired(out)
    except Exception:
        (out / "failed.txt").write_text(traceback.format_exc(), "utf8")
        raise
