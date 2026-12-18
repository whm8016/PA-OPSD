"""Train only on 420. Write stage and dev predictions before opening held targets."""

import functools
import json
import operator
import sys
import traceback
from pathlib import Path

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from .features import data, packet, src
from .learn import choices, fit_choice, gate, select, targets, variables

root = Path("outputs/pa_opsd")
packet_dir = root / "router_content_opd_20261212_r2/packet"
archive = root / "harness_public_20261216_r1"
summary = packet.tb.offline.summary


def dump(path, x):
    path.write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def lines(path, rows):
    with path.open("x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def inputs():
    data.verify(src)
    R = data.read_jsonl(archive / "public.jsonl")
    raw = functools.reduce(
        operator.iadd,
        [
            data.read_jsonl(src / f)
            for f in ["sft_memory_first.jsonl", "stage2.jsonl", data.DEV_PROMPTS]
        ],
        [],
    )
    assert len(raw) == len(R) == 700
    assert (
        [r["sample_id"] for r in raw]
        == [r["id"] for r in R]
        == data.read_json(archive / "manifest.json")["ids"]
    )
    old = data.read_jsonl(packet.ROUTER / "predictions_before_labels.jsonl")
    assert [(r["id"], r["prefix"]) for r in R[420:]] == [
        (r["id"], r["base_selected"]) for r in old
    ]
    return R, raw


def evaluate(rows):
    out = {}
    for head in ("reason", "content"):
        evals = [r for r in rows if r[head]]

        def score(method, k, head=head, evals=evals):
            return sum(bool(set(r[head]) & set(r["ranks"][method][:k])) for r in evals)

        out[head] = {
            "n": len(evals),
            "all": len(rows),
            "hits": {m: [score(m, k) for k in [1, 2, 3]] for m in rows[0]["ranks"]},
        }
    y = [r["gold"] for r in rows]
    out["diagnosis"] = {
        k: summary(y, [r["diag"][k] for r in rows]) for k in rows[0]["diag"]
    }
    for d in out["diagnosis"].values():
        for x in d["classes"].values():
            x["recall"] = x["correct"] / max(1, x["support"])
    return out


def run(out):
    R, raw = inputs()
    train = raw[:420]
    refs = [data.assistant_target(r) for r in train]
    y = np.array([r["diagnosis"] for r in refs])
    labels = np.unique(y)
    f = packet_dir / "folds.json"
    assert (
        data.digest(f)
        == "df52c8cd123af0592ada1ee3ed9e61c6e7a9278a69ddf71ea421ef6dd17933d5"
    )
    folds = data.read_json(f)
    assert folds["ids"] == [r["id"] for r in R[:420]]
    assert sorted(j for q in folds["folds"] for j in q["held"]) == list(range(420))
    for q in folds["folds"]:
        assert sorted(q["fit"] + q["held"]) == list(range(420))
        assert not any(
            data.overlaps(*[[train[i] for i in q[k]] for k in ("fit", "held")]).values()
        )
    dump(
        out / "config.json",
        {
            "sklearn": sklearn.__version__,
            "seed": 42,
            "ids": [r["id"] for r in R],
            "folds": folds,
            "public": data.digest(archive / "public.jsonl"),
            "code": {
                p.name: data.digest(p) for p in Path(__file__).parent.glob("*.py")
            },
            "seed_bootstrap": 42,
            "fit": 420,
            "stage": 140,
            "dev": 140,
            "judge_calls": 0,
            "selection": "maximize accuracy+macro_f1 on grouped OOF, tie by transfer then hits",
        },
    )
    models = {k: fit_choice(R[:420], refs, k) for k in ("reason", "content")}
    models["small"] = fit_choice(R[:420], refs, "reason", 10)
    dump(out / "ranker.json", models)
    preds = [
        {
            "id": r["id"],
            "qid": r["qid"],
            "ties": r["ties"],
            "diag": {"old": r["prefix"]},
            "ranks": {**r["base"], "card": r["card"], **select(r, models)},
        }
        for r in R[420:]
    ]
    selection = {}
    for strict, tag in [(False, "prefix"), (True, "strict")]:
        print("fit", tag, flush=True)
        X = [
            variables(r, *packet.tb.cc.unpack({"messages": p["messages"][:2]}), strict)
            for r, p in zip(R, raw, strict=True)
        ]
        core = [x[0] for x in X]
        oof = {}
        for q in folds["folds"]:
            for name, (_, p) in choices(X, y, q["fit"], q["held"]).items():
                oof.setdefault(name, np.zeros((420, 4)))[q["held"]] = p

        def mixtures(probs):
            for v in ["core", "text", "contrast"]:
                probs[v + "_average"] = np.mean(
                    [p for k, p in probs.items() if k.startswith(v + "_")], axis=0
                )
            probs["all"] = np.mean(
                [probs[v + "_average"] for v in ["core", "text", "contrast"]], axis=0
            )
            return probs

        scores = []
        for n, p in mixtures(oof).items():
            assert np.allclose(p.sum(1), 1)
            for bias in [1.0, 1.5, 2.0, 0.75]:
                z = gate(p, core[:420], labels, bias)
                s = summary(y.tolist(), z.tolist())
                scores.append(
                    {
                        "name": n,
                        "bias": bias,
                        "hits": s["correct"],
                        "macro": s["macro_f1"],
                        "transfer": s["classes"]["Transfer Deficit"]["correct"],
                    }
                )
        best = max(
            scores,
            key=lambda s: (s["hits"] / 420 + s["macro"], s["transfer"], s["hits"]),
        )
        print(best, flush=True)
        selection[tag] = {"best": best, "scores": scores}
        fits = choices(X, y, np.arange(420), np.arange(420, 700))
        joblib.dump(
            {k: m for k, (m, _) in fits.items()}, out / (tag + ".joblib"), compress=3
        )
        ps = mixtures({n: p for n, (_, p) in fits.items()})
        for n in [
            best["name"],
            "core_average",
            "text_average",
            "contrast_average",
            "all",
        ]:
            z = gate(ps[n], core[420:], labels, best["bias"])
            key = tag + "_" + n
            for row, pred in zip(preds, z, strict=True):
                row["diag"][key] = pred
                if n == best["name"]:
                    row["diag"][tag] = pred
        lines(
            out / (tag + "_oof.jsonl"),
            [
                {"id": r["id"], "gold": g, "pred": p}
                for r, g, p in zip(
                    R[:420],
                    y,
                    gate(oof[best["name"]], core[:420], labels, best["bias"]),
                    strict=True,
                )
            ],
        )
    dump(out / "selection.json", selection)
    lines(out / "blind.jsonl", preds)
    truths = [
        {"sample_id": r["sample_id"], "target": data.assistant_target(r)}
        for r in raw[420:560]
    ] + data.read_jsonl(src / data.DEV_REFERENCES)
    for r, p, t in zip(R[420:], preds, truths, strict=True):
        assert r["id"] == t["sample_id"]
        p["gold"] = t["target"]["diagnosis"]
        for k in ["reason", "content"]:
            p[k] = targets(r, t["target"][k])
    lines(out / "paired.jsonl", preds)
    result = {k: evaluate(v) for k, v in [("stage", preds[:140]), ("dev", preds[140:])]}
    dump(out / "summary.json", result)
    for name, z in result.items():
        print(name, z["reason"], z["content"])
        print(
            {
                n: (
                    d["correct"],
                    round(d["macro_f1"], 4),
                    d["classes"]["Transfer Deficit"]["correct"],
                )
                for n, d in z["diagnosis"].items()
            }
        )
    assert (
        result["dev"]["reason"]["n"] == 74
        and result["dev"]["reason"]["hits"]["alternating"][2] == 61
    )
    assert result["dev"]["diagnosis"]["old"]["correct"] == 111


def start(fn):
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    try:
        with threadpool_limits(1):
            fn(out)
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.log").write_text(traceback.format_exc(), encoding="utf8")
        raise
    (out / "status").write_text("complete")


if __name__ == "__main__":
    start(run)
