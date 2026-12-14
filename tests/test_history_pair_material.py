import pytest

from scripts.experiments.diagnosis_probe import history_pairs as pairs
from scripts.experiments.diagnosis_probe.pair_evidence_material import build


def event(qid, tag, day):
    return f"[{qid}] 题面\n知识点: {tag}\n时间: 2020-01-{day:02}\n结果: 正确"


@pytest.mark.parametrize("split", ["train", "dev"])
def test_bound_review_uses_only_strict_prior(tmp_path, monkeypatch, split):
    row = {
        "question_info": event(3, "代数", 3),
        "history_info": [event(1, "代数", 1), event(2, "几何", 2), event(4, "代数", 3)],
    }
    gold = "Recall Failure"
    monkeypatch.setattr(pairs, "load", lambda _: {"sample": (row, gold, "", "")})
    prefix = "" if split == "train" else "dev_"
    blind = tmp_path / (prefix + "blind.jsonl")
    answers = tmp_path / (prefix + "blind_answers.jsonl")
    pairs.archive.write_rows(blind, [dict(case="a", **pairs.public_case(row))])
    pairs.archive.write_rows(
        tmp_path / (prefix + "mapping.jsonl"),
        [{"case": "a", "key": "sample", "gold": gold}],
    )
    pairs.archive.write_rows(
        answers,
        [
            {
                "case": "a",
                "label": "insufficient",
                "position": 1,
                "qid": "1",
                "observation": "此前答对",
                "limitation": "缺少算式",
            }
        ],
    )
    bh, ah = map(pairs.archive.digest, (blind, answers))
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Changed blind panel"):
        build(tmp_path, split, out, ah, "wrong")
    with pytest.raises(ValueError, match="Changed reviewer submission"):
        build(tmp_path, split, out, "wrong", bh)
    build(tmp_path, split, out, ah, bh)
    examples = list(pairs.archive.rows(out / "examples.jsonl"))
    assert all("gold" not in r and "label" not in r for r in examples)
    assert all(
        r["history"] == [row["history_info"][i - 1] for i in r["original_positions"]]
        for r in examples
    )
    if split == "train":
        assert [r["original_positions"] for r in examples] == [[1, 2]]
        assert examples[0]["target"]["position"] == 1
    else:
        assert {r["arm"]: r["original_positions"] for r in examples} == {
            "full": [1, 2],
            "drop_primary": [2],
            "only_primary": [1],
            "drop_unrelated": [1],
        }
