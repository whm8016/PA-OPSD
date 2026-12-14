import json

import pytest

from scripts.experiments.opd_evolver import attribution as study
from scripts.experiments.opd_evolver import case_notes as notes


def test_observation_requires_verifiable_strictly_earlier_evidence():
    row = study.freeze()["sources"][0]
    earlier = study.evidence_card(row)
    raw = json.dumps(
        {"status": "observed", "note": "前题有一条可核查记录", "qids": [earlier["qid"]]}
    )
    found = notes.extract(row, raw)["citations"][0]
    with pytest.raises(ValueError):
        notes.extract(row, raw.replace("observed", "insufficient"))
    assert found["qid"] == earlier["qid"] and found["result"] == earlier["result"]
    with pytest.raises(ValueError):
        notes.extract(row, raw.replace(earlier["qid"], "future_or_missing"))


def test_repeated_historical_question_preserves_each_dated_attempt():
    row = next(r for r in study.freeze()["sources"] if r["case"] == "C1")
    value = notes.extract(
        row,
        json.dumps(
            {"status": "observed", "qids": ["4936", "5105"], "note": "带余除法重复作答"}
        ),
    )
    assert [x["qid"] for x in value["citations"]] == ["4936", "4936", "5105"]
    assert len({x["time"] for x in value["citations"][:2]}) == 2


def test_indexed_repair_preserves_full_case_and_all_earlier_choices():
    row = next(r for r in study.freeze()["sources"] if r["case"] == "C19")
    prompt, validate = notes.indexed_reader(row, row["problem"])
    assert prompt.startswith(row["problem"])
    mapping = dict(
        s.split("=") for s in prompt.split("H编号=题号：")[1].split("\n")[0].split()
    )
    assert "2269" not in mapping.values()
    ref = next(iter(mapping))
    data = validate(json.dumps({"refs": [ref], "note": "有历史作答可核查"}))
    assert data["citations"][0]["qid"] == mapping[ref]
    assert validate('{"refs":[],"note":"缺少同技能作答"}')["status"] == "insufficient"
    with pytest.raises(KeyError):
        validate('{"refs":["H99999"],"note":"无效"}')


def test_indexed_synthesis_binds_raw_references_to_verified_fields():
    cases = study.subset(study.freeze(), 1)
    observations = []
    for case in cases:
        card = study.evidence_card(case)
        observations.append(
            notes.extract(
                case,
                json.dumps(
                    {
                        "qids": [card["qid"]],
                        "status": "observed",
                        "note": "观察所选题的真实作答",
                    }
                ),
            )
        )
    _, resolve = notes.synthesis_reader(
        observations, "", lambda raw: study.checked(raw, cases)
    )
    last = 1 + len(observations[0]["citations"])
    raw = json.dumps(
        {
            "status": "rule",
            "rule": "优先对照同技能的历史记录。",
            "refs": ["R1", f"R{last}"],
        }
    )
    result = json.loads(resolve(raw))
    assert {c["case"] for c in result["citations"]} == {"E1", "C1"}
    with pytest.raises(KeyError):
        resolve(raw.replace("R1", "R999"))
    with pytest.raises(ValueError):
        resolve(
            json.dumps(
                {
                    "status": "rule",
                    "rule": "按R1推断E1中的原因",
                    "refs": ["R1", f"R{last}"],
                }
            )
        )


def test_all_cases_attempted_and_failed_case_can_be_repaired(tmp_path):
    plan = study.freeze()
    plan["sources"] = [r for r in plan["sources"] if int(r["case"][1:]) <= 2]
    plan["sizes"] = [1, 2]
    budgets = [100, 200]

    def failing(prompt, limit):
        if '"case":"C1"' in prompt:
            return ""
        return '{"status":"insufficient","note":"证据不足","qids":[]}'

    first = tmp_path / "first"
    first.mkdir()
    notes.run(plan, failing, first, budgets, workers=2)
    assert len(list(first.glob("note_*.json"))) == 4
    assert json.loads((first / "pairs_2.json").read_bytes())["status"] == "invalid"
    event = json.loads((first / "note_C1.json").read_bytes())
    assert [a["budget"] for a in event["attempts"]] == budgets
    (first / "note_C1.json").write_bytes(b'{"partial":')
    second = tmp_path / "second"
    second.mkdir()

    def repaired(prompt, limit):
        if prompt.startswith(notes.MAP):
            assert '"case":"C1"' in prompt
            return '{"status":"insufficient","note":"没有支持材料","qids":[]}'
        return '{"status":"insufficient"}'

    notes.run(plan, repaired, second, budgets, workers=1, reuse=first)
    assert (
        json.loads((second / "pairs_2.json").read_bytes())["status"] == "insufficient"
    )
    assert json.loads((second / "coverage.json").read_bytes())["valid_cases"] == 4
    assert "replaced_corrupt_cache" in json.loads(
        (second / "note_C1.json").read_bytes()
    )
    third = tmp_path / "third"
    third.mkdir()

    def no_call(*_):
        raise AssertionError("validated prefix must be reused")

    notes.run(plan, no_call, third, budgets, workers=2, reuse=second)
