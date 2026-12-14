import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.experiments.opd_evolver import attribution as study


def test_real_freeze_nested_and_disjoint():
    plan = study.freeze()
    assert len(plan["panel"]) == 86
    assert {r["case"] for r in study.subset(plan, 1)} == {"E1", "C1"}
    assert len(study.subset(plan, 4)) == 8
    train = {r["id"]: r for r in study.read_rows(study.BUNDLE / "train.jsonl")}
    occupied = set().union(
        *(study.keys(r) for r in study.read_rows(study.BUNDLE / "dev.jsonl"))
    )
    for row in plan["sources"]:
        source = train[row["id"]]
        assert not occupied & study.keys(source)
        occupied.update(study.keys(source))


def test_evidence_must_belong_to_cited_history():
    cases = [
        {
            "case": key,
            "problem": f"历史作答\n[{qid}]\n历史题目文本\n知识点: 面积, 底\n结果: 正确\n当前题\n[3]\n当前题目文本",
        }
        for key, qid in (("E1", 1), ("C1", 2))
    ]
    cites = [
        {"case": key, "qid": qid, "skill": "面积", "result": "正确"}
        for key, qid in (("E1", 1), ("C1", 2))
    ]
    value = {"status": "rule", "rule": "检查同技能证据", "citations": cites}
    assert study.checked(json.dumps(value), cases) == value["rule"]
    cites[0]["result"] = "错误"
    with pytest.raises(ValueError):
        study.checked(json.dumps(value), cases)
    cites[0]["result"] = "正确"
    cites[0]["qid"] = 3
    with pytest.raises(KeyError):
        study.checked(json.dumps(value), cases)


def test_abstention_and_invalid_rule_are_distinct(tmp_path):
    plan = study.freeze("legacy")
    plan["panel"] = [
        {"id": i, "gold": g, "problem": "case"} for i, g in enumerate(study.LABELS)
    ]
    for writer in study.WRITERS:
        folder = tmp_path / writer
        folder.mkdir()
        study.save(
            folder / "status.json",
            {"stage": writer, "plan_sha256": "hash", "state": "complete"},
        )
        study.save(folder / "pairs_1.json", {"status": "invalid"})
        study.save(
            folder / "pairs_4.json",
            {"status": "insufficient", "raw": '{"status":"insufficient"}'},
        )
    responses = iter([json.dumps({"diagnosis": g}) for g in study.LABELS[:3]] + ["bad"])
    study.evaluate(plan, tmp_path, "hash", lambda *_: next(responses), tmp_path)
    scores = json.loads((tmp_path / "comparison.json").read_text())
    assert scores["none"]["macro_f1"] == 0.75
    assert scores["none"]["matrix"][3][-1] == 1
    assert scores["bupt_1"]["n_scored"] == 0
    assert scores["bupt_4"]["abstained"]
    assert not scores["bupt_4"]["eligible_for_confirmation"]


def test_rejected_four_case_default_stops_before_model_load(tmp_path):
    old = Path("outputs/pa_opsd/opdevolver_20261208_r1")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.experiments.opd_evolver.executor",
            "--model",
            "unused",
            "--upstream",
            "unused",
            "--arm",
            "both",
            "--data",
            str(old / "input_03/update.jsonl"),
            "--score",
            str(old / "score_03"),
            "--out",
            str(tmp_path / "trial"),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert proc.returncode != 0 and "explicit --engineering-smoke" in proc.stderr


def test_freeze_uses_complete_official_history():
    plan = study.freeze()
    expected = {}
    for filename in ("train.jsonl", "prompts.jsonl"):
        for row in study.read_rows(
            Path("outputs/pa_opsd/gold_split_20261120/development") / filename
        ):
            prompt = row["messages"][1]["content"]
            expected[row["sample_id"]] = prompt.split("### INTERACTION HISTORY\n")[
                1
            ].split("\n\n### CURRENT QUESTION\n")[0]
    for row in plan["sources"] + plan["panel"]:
        actual = row["problem"].split("\n当前题\n")[0].removeprefix("历史作答\n")
        assert actual == expected[row["id"]]


def test_old_prediction_does_not_score_as_full_history():
    from scripts.experiments.opd_evolver.fast import verify_prompt

    run = Path("outputs/pa_opsd/opdevolver_20261208_r1")
    old_input = study.read_rows(run / "input_03/admission.jsonl")[0]
    record = study.read_rows(run / "fast_01/admission.jsonl")[0]["baseline"]
    full = {**old_input, "problem": study.full_problems()[old_input["task_id"]]}
    verify_prompt(record, old_input)
    with pytest.raises(ValueError, match="different history"):
        verify_prompt(record, full)


def test_writer_reads_every_full_case_and_saves_nested_results(tmp_path):
    plan = study.freeze("legacy")
    inputs = []

    def capture(prompt, budget):
        inputs.append(prompt)
        return '{"status":"insufficient"}'

    study.induce(plan, capture, tmp_path)
    assert len(inputs) == 8
    for i, prompt in enumerate(inputs):
        key = ("C" if i % 2 else "E") + str(i // 2 + 1)
        row = next(r for r in plan["sources"] if r["case"] == key)
        assert (
            json.loads(prompt.split("\n当前完整案例：")[1])["problem"] == row["problem"]
        )
    for size in (1, 4):
        event = json.loads((tmp_path / f"pairs_{size}.json").read_bytes())
        assert event["case"] == f"C{size}" and event["status"] == "insufficient"


def test_expanded_source_is_pinned_balanced_and_nested():
    plan = study.freeze()
    assert plan["sizes"] == [1, 4, 24]
    assert len(plan["sources"]) == 48
    assert plan["counts"][study.TARGET]["rows"] == 35
    assert plan["counts"][study.CONTROL]["rows"] == 110
    assert len(study.subset(plan, 24)) == 48
    assert plan["source_archive"]["rows"] == 420


def test_can_recover_after_insufficient_using_previous_evidence(tmp_path):
    plan = study.freeze()
    plan["sizes"] = [1]
    plan["sources"] = study.subset(plan, 1)
    e, c = plan["sources"]
    probes = []

    def answer(prompt, _):
        probes.append(prompt)
        if len(probes) == 1:
            return '{"status":"insufficient"}'
        cards = json.loads(
            prompt.split("须说明证据局限：")[1].split("\n当前完整案例：")[0]
        )
        assert cards == [study.evidence_card(e)]
        return json.dumps(
            {
                "status": "rule",
                "rule": "比较前后知识点",
                "citations": [cards[0], study.evidence_card(c)],
            }
        )

    study.induce(plan, answer, tmp_path)
    assert json.loads((tmp_path / "pairs_1.json").read_bytes())["status"] == "cited"
    assert len(probes) == 2


def test_gpu_gate_handles_missing_abstained_and_wrong_receipt(tmp_path):
    plan = {"sizes": [1], "sources": [], "citation_schema": "fields"}
    assert not study.gpu_decision(plan, tmp_path, "a")["gpu_needed"]
    folder = tmp_path / "bupt"
    folder.mkdir()
    study.save(
        folder / "status.json",
        {"stage": "bupt", "state": "complete", "plan_sha256": "a"},
    )
    study.save(
        folder / "pairs_1.json",
        {"status": "insufficient", "raw": '{"status":"insufficient"}'},
    )
    assert not study.gpu_decision(plan, tmp_path, "a")["gpu_needed"]
    with pytest.raises(ValueError):
        study.gpu_decision(plan, tmp_path, "b")
    evaluation = tmp_path / "evaluate-primary"
    evaluation.mkdir()
    study.save(
        evaluation / "status.json",
        {"stage": "evaluate-primary", "state": "complete", "plan_sha256": "a"},
    )
    assert study.gpu_decision(plan, tmp_path, "a") == {
        "gpu_needed": False,
        "reason": "evaluate-primary_complete",
    }


def test_scope_accounts_for_failures_and_spillover():
    t, c, other = study.TARGET, study.CONTROL, study.LABELS[1]
    counts = study.scope_counts(
        [t, t, c, other, t], [c, c, c, other, None], [t, None, None, t, t]
    )
    assert counts["target_error"] == {"n": 2, "fixed": 1, "lost": 0}
    assert counts["correct_procedural"] == {"n": 1, "fixed": 0, "lost": 1}
    assert counts["other"] == {"n": 2, "fixed": 1, "lost": 1}


def test_primary_rule_has_to_improve_on_definitions(tmp_path):
    t, c = study.TARGET, study.CONTROL
    sources = [
        {
            "case": key,
            "problem": f"历史作答\n[{i}]\n知识点: 加法\n结果: 正确\n当前题\n题",
        }
        for i, key in enumerate(("E1", "C1"), 1)
    ]
    raw = json.dumps(
        {
            "status": "rule",
            "rule": "检查历史证据",
            "citations": [
                {"case": r["case"], "qid": i, "result": "正确", "skill": "加法"}
                for i, r in enumerate(sources, 1)
            ],
        }
    )
    plan = {
        "panel": [
            {"id": i, "gold": label, "problem": f"问题{i}"}
            for i, label in enumerate((t, c))
        ],
        "sources": sources,
        "sizes": [1],
        "source_archive": {"kind": "prefix420"},
        "primary_arm": "bupt_1",
        "citation_schema": "fields",
        "diagnosis_definitions": "两条官方定义",
        "diagnosis_budget": 64,
    }
    for writer in study.WRITERS:
        folder = tmp_path / writer
        folder.mkdir()
        study.save(
            folder / "status.json",
            {"stage": writer, "plan_sha256": "x", "state": "complete"},
        )
        study.save(folder / "pairs_1.json", {"status": "cited", "raw": raw})

    def answer(prompt, _):
        label = t if "两条官方定义" in prompt and "问题0" in prompt else c
        return json.dumps({"diagnosis": label})

    study.evaluate(plan, tmp_path, "x", answer, tmp_path)
    scores = json.loads((tmp_path / "comparison.json").read_bytes())
    assert scores["bupt_1"]["baseline_groups"]["target_error"] == {
        "n": 1,
        "fixed": 1,
        "lost": 0,
    }
    assert not scores["bupt_1"]["eligible_for_confirmation"]
