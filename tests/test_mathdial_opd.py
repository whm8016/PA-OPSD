import json
from pathlib import Path

import pytest

from scripts.experiments.mathdial_opd.data import MOVES, prepare, read_jsonl
from scripts.experiments.mathdial_opd.score import load_run, summarize


def test_frozen_data(tmp_path):
    out = tmp_path / "split"
    prepare(Path("data/mathdial/hf/train.jsonl"), out)
    probe, train, dev = (
        read_jsonl(out / f"{k}.jsonl") for k in ("probe", "train", "dev")
    )
    assert {x["move"] for x in probe[:4]} == set(MOVES)
    assert all(x["confusion"] for x in train + probe)
    assert all(x["wrong_confusion"] and x["qid"] != x["donor_qid"] for x in probe)
    for a, b in ((train, dev), (probe, train), (probe, dev)):
        assert {x["qid"] for x in a}.isdisjoint(x["qid"] for x in b)
    original = read_jsonl("data/mathdial/hf/train.jsonl")
    for row in train + dev + probe:
        idx, turn = map(int, row["id"].split("."))
        raw = original[idx]["conversation"].split("|EOM|")
        assert row["history"].splitlines()[-1].strip() in (
            "Student: " + raw[turn - 1].split(":", 1)[1].strip()
        )
        assert raw[turn].strip().endswith(row["reply"])
    assert (
        json.loads((out / "manifest.json").read_text())["files"]["blind"]["questions"]
        == 100
    )


def test_missing_predictions_stay_in_denominator():
    truth = [{"id": str(i), "qid": str(i), "move": m} for i, m in enumerate(MOVES)]
    report, _, _ = summarize(
        truth, {"0": {"probabilities": [1, 0, 0, 0]}}, "probabilities"
    )
    assert (report["correct"], report["invalid"], report["n"], report["macro_f1"]) == (
        1,
        3,
        4,
        25,
    )


def test_score_rejects_different_context(tmp_path):
    (tmp_path / "start.json").write_text(
        json.dumps({"ids": [], "data_sha256": "other"})
    )
    (tmp_path / "rows.jsonl").touch()
    with pytest.raises(ValueError, match="hash"):
        load_run(tmp_path, [], "expected")


def test_blind_keeps_missing_and_masks_identity(tmp_path, monkeypatch):
    import hashlib
    import sys

    from scripts.experiments.mathdial_opd import blind

    row = {
        "id": "r",
        "qid": "q",
        "move": "focus",
        "history": "Student: 5",
        "question": "2+2?",
        "mistake": "5",
    }
    raw = (json.dumps(row) + "\n").encode()
    digest = hashlib.sha256(raw).hexdigest()
    for name in ("dev", "blind"):
        (tmp_path / f"{name}.jsonl").write_bytes(raw)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"files": {name: {"sha256": digest} for name in ("dev", "blind")}})
    )
    for label in ("B", "D"):
        folder = tmp_path / label
        folder.mkdir()
        (folder / "start.json").write_text(
            json.dumps({"ids": ["r"], "adapter": label, "data_sha256": digest})
        )
        (folder / "rows.jsonl").write_text(
            ""
            if label == "B"
            else json.dumps(
                {"id": "r", "qid": "q", "gold": "focus", "reply": "Count two more."}
            )
        )
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "blind",
            "--data",
            str(tmp_path),
            "--run-b",
            str(tmp_path / "B"),
            "--run-d",
            str(tmp_path / "D"),
            "--out",
            str(out),
        ],
    )
    blind.main()
    (case,) = read_jsonl(out / "review.jsonl")
    (key,) = read_jsonl(out / "key.jsonl")
    for side in ("left", "right"):
        assert case[side] == ("" if key[side] == "B" else "Count two more.")
    assert "gold" not in case and "adapter" not in case
