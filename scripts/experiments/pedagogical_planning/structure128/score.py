"""Official baseline resume, exact offline cross-checks and paired outputs."""

import json, sys, io, shutil, contextlib, traceback
from collections import Counter
from .build import ROOT, ARCH, DK, LABELS, official, load, sha, save, rows, line


def metric(g, p):
    assert len(g) == len(p) and set(g) <= set(LABELS) and set(p) <= set(LABELS + [""])
    tp = Counter(y for y, a in zip(g, p) if y == a)
    gold = Counter(g)
    pred = Counter(p)
    labels = sorted(set(g) | set(p))
    tab = {
        y: dict(
            gold=gold[y],
            pred=pred[y],
            tp=tp[y],
            recall=tp[y] / max(1, gold[y]),
            f1=2 * tp[y] / (gold[y] + pred[y]),
        )
        for y in labels
    }
    mean = lambda keys: sum(tab.get(y, {}).get("f1", 0) for y in keys) / len(keys)
    return dict(
        n=len(g),
        correct=sum(tp.values()),
        official_set_f1=mean(labels),
        fixed_four=mean(LABELS),
        per_class=tab,
        confusion={y: dict(Counter(a for t, a in zip(g, p) if t == y)) for y in LABELS},
    )


def unique(f):
    v = list(rows(f))
    d = {a["_key"]: a for a in v}
    assert len(v) == len(d)
    return d


def check(out, source, panel=None):
    official()
    import compute_ai_tutor_eval_metrics as m

    inputs = unique(ARCH / "inputs.jsonl")
    gold = unique(ARCH / "gold.jsonl")
    b = unique(ARCH / "base.jsonl")
    assert (
        set(inputs)
        == set(gold)
        == set(b)
        == set(load(panel or ROOT / "data01/panel.json")["dev"])
    )
    assert (
        sha(DK / "official.metrics.jsonl")
        == "197a8a01b76e736fdab368f7e32d8e3d517a4b209a149bae647211f552d34ed7"
    )
    assert (
        sha(ARCH / "base.jsonl") == load(DK / "settings.json")["pred"]
        and sha(ARCH / "gold.jsonl") == load(DK / "settings.json")["gold"]
    )
    a = b if source == "base" else unique(ROOT / source / "result/pred.jsonl")
    assert set(a) == set(b) or (len(a) == 2 and set(a) == set(list(inputs)[:2]))
    ids = [k for k in inputs if k in a]
    g = [gold[k]["diagnosis"] for k in ids]
    d = dict(n=len(ids), api=0, source=source)

    def exact(u, k):
        x = m._extract_memory_items(u[k])
        y = m._extract_memory_items(gold[k])
        return [j < len(x) and m._exact_match_memory(y[j], x[j]) for j in range(3)]

    for name, u in [("base", b), ("model", a)]:
        d[name] = metric(g, [m._norm_text(u[k]["diagnosis"]) for k in ids])
        d[name]["exact_only"] = [sum(exact(u, k)[j] for k in ids) for j in range(3)]
    d["pairs"] = Counter()
    with (out / "pairs.jsonl").open("x", encoding="utf8") as f:
        for k, y in zip(ids, g):
            x = b[k]["diagnosis"]
            z = a[k]["diagnosis"]
            d["pairs"][f"{int(x == y)}->{int(z == y)}"] += 1
            line(
                f,
                dict(
                    id=k,
                    gold=y,
                    base=x,
                    model=z,
                    base_exact=exact(b, k),
                    model_exact=exact(a, k),
                ),
            )
    if source == "base":
        cache = unique(DK / "official.metrics.jsonl")
        assert (
            set(cache) == set(ids)
            and len(ids) == 140
            and all(
                cache[k]["diagnosis_pred"] == b[k]["diagnosis"]
                and cache[k]["diagnosis_gold"] == gold[k]["diagnosis"]
                for k in ids
            )
        )
        cached = out / "official.metrics.jsonl"
        shutil.copy(DK / "official.metrics.jsonl", cached)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert (
                m.main(
                    [
                        "--pred",
                        str(ARCH / "base.jsonl"),
                        "--gold",
                        str(ARCH / "gold.jsonl"),
                        "--out",
                        str(cached),
                        "--limit",
                        "140",
                    ]
                )
                == 0
            )
        text = buf.getvalue()
        (out / "official.log").write_text(text, "utf8")
        v = json.loads(text[text.index('{\n  "pred"') :])
        assert v["new"] == 0 and v["samples"] == 140 and v["missing_gold"] == 0
        assert all(
            abs(f["f1"] - d["base"]["per_class"][k]["f1"]) < 1e-10
            for k, f in v["diagnosis_per_label"].items()
        )
        save(out / "official.json", v)
    save(out / "results.json", d)
    print(d["model"], d["pairs"])


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        check(out, sys.argv[2])
    except Exception:
        (out / "failed.txt").write_text(traceback.format_exc(), "utf8")
        raise
