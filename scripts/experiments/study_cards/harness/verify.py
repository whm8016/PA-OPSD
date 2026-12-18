"""Reconstruct all 280 inputs from public messages; test counterfactual slot mapping."""

from pathlib import Path

import joblib

from .experiment import data, dump, inputs, lines, packet, root, start, summary
from .features import fields
from .harness import Harness, classifier, combine, read_models
from .memory import memory_root
from .swap import intervene

swap = root / "harness_swap_20261216_r1"
mem = root / "harness_memory_20261216_r4"


def run(out):
    R, raw = inputs()
    engine = Harness()
    audit_model = joblib.load(classifier / "model560.joblib")
    responses = [
        r
        for p in ["transfer_temporal/system", "system/adaptive"]
        for r in data.read_jsonl(memory_root / p / "predictions.jsonl")
    ]
    priors = {p["_key"]: p for p in responses}
    swaps = data.read_jsonl(swap / "blind.jsonl")[84:]
    cached = data.read_jsonl(mem / "blind.jsonl")
    diag = data.read_jsonl(classifier / "blind.jsonl")
    dump(
        out / "config.json",
        {
            "seed": 42,
            "ids": [r["id"] for r in R[420:]],
            "code": {
                p.name: data.digest(p) for p in Path(__file__).parent.glob("*.py")
            },
            "artifacts": {
                p.name: data.digest(p)
                for p in [
                    classifier / "model420.joblib",
                    classifier / "model560.joblib",
                    root / "harness_choice_20261216_r1/ranker.json",
                ]
            },
        },
    )
    rows = []
    for i, (r, p, s, z) in enumerate(
        zip(R[420:], raw[420:], swaps, cached, strict=True)
    ):
        key = r["id"]
        assert key == s["id"] == z["id"] == p["sample_id"]
        public = {"sample_id": key, "messages": p["messages"][:2]}
        reply = engine.predict(public, priors[key], raw=True)
        assert reply["positions"] == combine(s["orig"])
        assert [m["answer"] for m in reply["memory"]] == z["after"] and reply[
            "memory_trace"
        ] == z["edits"]
        current, hist = packet.tb.cc.unpack(public)
        assert len(set(reply["positions"])) == len(reply["positions"]) <= 3
        for j in reply["positions"]:
            assert fields(hist[j - 1])["date"] < fields(current)["date"]
            assert fields(hist[j - 1])["qid"] != r["qid"]
        variants = read_models(engine.model, r, public)
        if i >= 140:
            v = diag[i - 140]
            assert v["id"] == key and v["diag"]["420chosen"] == reply["prediction"]
            for size, readings in [
                ("420", variants),
                ("560", read_models(audit_model, r, public)),
            ]:
                assert all(x == v["diag"][size + k] for k, x in readings.items())
        if i % 10 == 0:
            h2, mapping = intervene(current, hist)
            msg = public["messages"][1]
            new_msg = dict(
                msg, content=msg["content"].replace("\n\n".join(hist), "\n\n".join(h2))
            )
            result = engine.predict(
                {"sample_id": key, "messages": [public["messages"][0], new_msg]},
                raw=True,
            )
            assert [mapping[x] for x in result["positions"]] == combine(s["swap"])
        rows.append(dict(**reply, candidates=variants))
        if i % 50 == 0:
            print(i, flush=True)
    lines(out / "public_readout.jsonl", rows)
    gold = [data.assistant_target(p)["diagnosis"] for p in raw[420:560]]
    report = {
        k: summary(gold, [r["candidates"][k] for r in rows[:140]])
        for k in rows[0]["candidates"]
    }
    report["old"] = summary(gold, [r["baseline"] for r in rows[:140]])
    dump(out / "stage.json", report)
    print(
        {
            k: (
                s["correct"],
                s["macro_f1"],
                s["classes"]["Transfer Deficit"]["correct"],
            )
            for k, s in report.items()
        }
    )


if __name__ == "__main__":
    start(run)
