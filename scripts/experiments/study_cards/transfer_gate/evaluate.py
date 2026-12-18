"""Read frozen decisions, verify saved-model deployment readout, then join labels."""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import f1_score

from ..harness.audit import macro
from ..harness.experiment import data, dump, lines, src, start
from .context import encode
from .trial import P, T, route


def run(out):
    d = Path(sys.argv[2])
    assert __debug__ and (d / "status").read_text() == "complete"
    for n, h in data.read_json(d / "freeze.json").items():
        assert data.digest(d / n) == h
    for p, h in data.read_json(d / "config.json")["files"].items():
        assert data.digest(Path(p)) == h
    rows = data.read_jsonl(d / "blind.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == 280
    cfg = data.read_json(d / "selection.json")
    stage = data.read_jsonl(src / "stage2.jsonl")
    dev = data.read_jsonl(src / data.DEV_PROMPTS)
    pub = []
    for row, r in zip(stage + dev, rows, strict=True):
        assert r["id"] == row["sample_id"]
        m = row["messages"][1]["content"].split("\n\n### MEMORY QUERIES\n")[0]
        assert all(
            "\n知识点:" in s
            for s in m.replace("\n\n### CURRENT QUESTION\n", "\n\n").split("\n\n[")
        )
        pub.append(encode({"messages": [{}, {"content": m}]}))
    x = [np.stack(t) for t in zip(*pub, strict=True)]
    models = joblib.load(d / "models.joblib")
    for key, (scale, clf) in models.items():
        a = {"question": x[0], "history": x[1], "both": np.column_stack(x)}[
            key.split("_")[0]
        ]
        p = clf.predict_proba(scale.transform(a).clip(-4, 4))[:, 1]
        np.testing.assert_allclose(
            [r["probs"][key] for r in rows], p, rtol=0, atol=1e-12
        )
        decision = route([r["old"] for r in rows], p, cfg["chosen"][key]["threshold"])
        assert list(decision) == [r["arms"][key] for r in rows]
    refs = data.read_jsonl(src / data.DEV_REFERENCES)
    gold = [data.assistant_target(r)["diagnosis"] for r in stage] + [
        r["target"]["diagnosis"] for r in refs
    ]
    assert [r["id"] for r in rows] == [r["sample_id"] for r in stage + refs]
    for r, g in zip(rows, gold, strict=True):
        assert r["selected"] == r["arms"][cfg["best"]]
        if r["selected"] != r["old"]:
            assert {r["selected"], r["old"]} == {P, T}
        r["gold"] = g
    lines(out / "paired.jsonl", rows)
    report = {}
    for pool, part in [
        ("stage", rows[:140]),
        ("dev", rows[140:]),
        ("train_select", data.read_jsonl(d / "oof.jsonl")),
    ]:
        table = report[pool] = {}
        for key in part[0]["arms"]:
            pred = [r["arms"][key] for r in part]
            v = macro(part, pred)
            assert (
                abs(
                    f1_score([r["gold"] for r in part], pred, average="macro")
                    - v["macro_f1"]
                )
                < 1e-10
            )
            v["changes"] = sum(p != r["old"] for r, p in zip(part, pred, strict=True))
            table[key] = v
        print(
            pool,
            [
                (
                    k,
                    v["correct"],
                    round(v["macro_f1"], 4),
                    v["classes"][T]["correct"],
                    v["classes"][T]["predicted"],
                )
                for k, v in table.items()
            ],
        )
    dump(out / "results.json", report)
    dump(
        out / "manifest.json",
        {
            "input": str(d),
            "freeze": data.digest(d / "freeze.json"),
            "code": data.digest(Path(__file__)),
            "best": cfg["best"],
            "judge": 0,
            "sealed": 0,
            "queries_removed": 280,
        },
    )


if __name__ == "__main__":
    start(run)
