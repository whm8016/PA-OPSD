from scripts.experiments.longtutor_reeval import run as ar
from scripts.experiments.opd_evolver import conditional_memory as mem
from scripts.experiments.opd_evolver import conditional_packet as experiment


def test_smoke_reused_and_completed_generation_is_idempotent(tmp_path, monkeypatch):
    import socket

    from scripts.experiments.diagnosis_probe import eval_official_labels as ev
    from scripts.experiments.gold_evidence_first import scale

    ids = ["a", "b", "c"]
    ar.write_json(tmp_path / "binding.json", {})
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setattr(experiment, "verify", lambda _: ({}, ids))
    monkeypatch.setattr(experiment, "verify_rendered", lambda *_: None)
    monkeypatch.setattr(ev, "check_base_directory", lambda _: None)
    monkeypatch.setattr(scale, "verify_runtime", lambda *_: None)
    seen = []

    def infer(_packet, _model, out, _py, _port, **kwargs):
        (count,) = kwargs["run_sizes"]
        if count == 2:
            assert _port == initial_port
            # Keep the smoke socket occupied across the handoff to full inference.
            lingering.bind(("127.0.0.1", _port))
            lingering.listen()
        else:
            assert _port != initial_port and _port > 0
        folder = out / ar.BASE_NAME
        folder.mkdir(exist_ok=True)
        file = folder / f"official_{count}.jsonl"
        old = list(ar.rows(file)) if file.exists() else []
        todo = [k for k in ids[:count] if k not in {r["_key"] for r in old}]
        seen.extend(todo)
        ar.write_rows(
            file,
            old
            + [{"_key": k, "diagnosis": "Recall Failure", "reason": ""} for k in todo],
        )

    monkeypatch.setattr(scale, "infer", infer)
    out = tmp_path / "generated"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        initial_port = probe.getsockname()[1]
    with socket.socket() as lingering:
        experiment.generate(tmp_path, tmp_path, out, initial_port)
        experiment.generate(tmp_path, tmp_path, out, initial_port)
    assert seen == ids


def interaction(qid, when, result="正确"):
    return f"[{qid}]\n填空: 求面积。\n知识点: 面积\n时间: 2020-01-{when:02}T00:00:00\n结果: {result}"


def test_gate_uses_only_strict_previous_attempts():
    row = {
        "question_info": interaction(3, 10, "错误"),
        "history_info": [
            interaction(1, 1),
            interaction(2, 2),
            interaction(3, 3),
            interaction(4, 10, "错误"),
        ],
    }
    facts = mem.evidence(row)
    assert mem.triggers(facts, "shared")
    assert facts["shared"]["last_right"]["position"] == 2
    assert facts["shared"]["n"] == 2
    row["history_info"][1] = interaction(2, 6)
    assert not mem.triggers(mem.evidence(row), "shared")


def test_full_card_control_on_inactive_rows(tmp_path, monkeypatch):
    # Two inactive rows deliberately differ with and without the card.
    ids = ["a", "b", "c"]
    full = [
        {
            "id": k,
            "gold": "Recall Failure",
            "always": "Recall Failure",
            "selective": "Recall Failure" if k == "a" else "Procedural Error",
            "active": k == "a",
        }
        for k in ids
    ]
    ar.write_rows(tmp_path / "card140.jsonl", full)
    ar.write_json(tmp_path / "binding.json", {})
    model_dir = tmp_path / ar.BASE_NAME
    model_dir.mkdir()
    pred = model_dir / "official_1.jsonl"
    ar.write_rows(pred, [{"_key": "a", "diagnosis": ""}])
    settings = {
        "n": 1,
        "model": ar.BASE_NAME,
        "packet": ar.digest(tmp_path / "binding.json"),
    }
    ar.write_json(tmp_path / "settings.json", settings)
    ar.write_json(
        tmp_path / "receipt.json", {**settings, "prediction": ar.digest(pred)}
    )
    monkeypatch.setattr(
        experiment,
        "verify",
        lambda _: (
            {"control": ar.digest(tmp_path / "card140.jsonl"), "full_ids": ids},
            ["a"],
        ),
    )
    monkeypatch.setattr(
        mem,
        "packet",
        lambda *_: (
            {},
            {k: {"question_info": interaction(i, 9)} for i, k in enumerate(ids)},
        ),
    )
    experiment.score(tmp_path, tmp_path, tmp_path, tmp_path / "scores")
    report = ar.read_json(tmp_path / "scores/diagnosis.json")
    assert report["n"] == 3 and report["card_for_all"]["correct"] == 3
    treatment = report["same_card_plus_conditional_experience"]
    assert (
        treatment["correct"] == 2
        and treatment["confusion"]["Recall Failure"]["invalid"] == 1
    )
