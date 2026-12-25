import pytest
import torch

from scripts.experiments.dk_joint42 import SRC, R, read, rows, sha
from scripts.experiments.dk_joint42.blind import assignment, audit, source
from scripts.experiments.dk_joint42.deterministic import (
    fingerprint,
    require_determinism,
)
from scripts.experiments.dk_joint42.history import archive, examine


def test_fingerprint(monkeypatch):
    from torch.optim.optimizer import register_optimizer_step_post_hook

    prev = torch.are_deterministic_algorithms_enabled()
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        require_determinism()
        p = torch.nn.Parameter(torch.tensor([2.0, 3.0, 4.0]))
        o = torch.optim.AdamW([p], lr=5e-5, weight_decay=0)
        at_step = []
        start = fingerprint([p])

        def save(opt, args, kwargs):
            at_step.append(fingerprint(opt.param_groups[0]["params"]))

        with register_optimizer_step_post_hook(save):
            p.square().sum().backward()
            o.step()
        assert at_step == [fingerprint([p])]
        assert start["weights_sha256"] != at_step[0]["weights_sha256"]
        assert sha(SRC / "deterministic.py") == read(R / "protocol02.json")["source"]
    finally:
        torch.use_deterministic_algorithms(prev)


def test_blind_assignment():
    batch = source()
    assert len(batch) == 86
    m = assignment()
    assert set(m) == set(map(str, batch.keys()))
    assert all(sorted(a) == ["a", "b", "start"] for a in m.values())
    audit(["2 P,M,UD y错 z代答"])
    for x in ["2 P,M,UD y错", "2 P,M y错", "2 P,P,K z错", "2 P,P,P z多"]:
        with pytest.raises(AssertionError):
            audit([x])


def test_raw_history_matches_first_round():
    ref = rows(R / "train_history01/history.jsonl")
    for (x, ev), z in zip(archive(False), ref, strict=True):
        assert x["id"] == z["id"]
        assert {k: v for k, v in z["a"].items() if k != "target"} == examine(
            x, ev, x["content"]
        )
        assert not examine(x, ev, "[999999]")["visible"]
    assert len(archive(True)) == 140


def test_paired_flags_have_an_explicit_direction():
    from scripts.experiments.dk_joint42.diagnostics import counts, marked

    assert counts(
        [True, True, False, True, False], [False, True, True, False, False]
    ) == {"n": 5, "both": 1, "first_only": 2, "second_only": 1, "neither": 1}
    with pytest.raises(AssertionError):
        counts([True], [])
    a, b = marked("blind01", "labels"), marked("past01", "sha")
    assert set(b) == set(range(1, 141)) and len(a) == 86
    assert all(b[i]["current"] == x["q"] for i, x in a.items())


@pytest.mark.parametrize(
    ("part", "file", "training"),
    [
        ("train", "sft_legacy.jsonl", True),
        ("dev", "dev_prompts.jsonl", False),
    ],
)
def test_public_cards_reconstructed_from_records(part, file, training):
    from scripts.experiments.dk_joint42 import load
    from scripts.experiments.dk_joint42.state import raw, state, summarize

    directory = R / "state01"
    verified = read(directory / "summary.json")
    old = {x["sample_id"]: x for x in rows(raw / file)}
    data = load()[0 if training else 1]
    records = rows(directory / (part + ".jsonl"))
    assert len(records) == len(data)
    for i, (x, rec) in enumerate(zip(data, records, strict=True), 1):
        assert state(x, old[x["id"]], i, training) == rec
    assert summarize(records)["strict"] == verified[part]["strict"]
    assert verified[part]["tied"] + verified[part]["strict"] == 199 * len(records)
    # Recheck that a mismatch in the student's aggregate cannot pass as identical.
    from copy import deepcopy

    bad = deepcopy(data[0])
    bad["public"][1]["content"] = bad["public"][1]["content"].replace(
        '"正确数": ', '"正确数": 99'
    )
    with pytest.raises(AssertionError):
        state(bad, old[bad["id"]], 1, training)
