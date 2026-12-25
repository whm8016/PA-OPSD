import json
from scripts.experiments.pedagogical_planning.structure128 import build, score


def test_metrics_empty_and_error():
    a, b, c, d = build.LABELS
    x = score.metric([a, b, c, d], [a, c, c, ""])
    assert x["correct"] == 2
    assert x["per_class"][""]["pred"] == 1
    assert abs(x["official_set_f1"] - (1 + 2 / 3) / 5) < 1e-12
    assert abs(x["fixed_four"] - (1 + 2 / 3) / 4) < 1e-12
    assert x["confusion"][b][c] == 1 and x["confusion"][d][""] == 1


def test_target_spans():
    tok = build.Tokenizer.from_file(str(build.TOK))
    gold = dict(
        memory=[dict(answer=x) for x in ['a"b', "7", "Unknown"]],
        diagnosis="Transfer Deficit",
        reason="没有依据",
        strategy="Analogical Transfer",
        content="请看。",
    )
    r = build.full(tok, 3, [111, 222], gold)
    assert json.loads(tok.decode(r["tokens"]))["diagnosis"] == gold["diagnosis"]
    for name, value in zip(
        ["Q1", "Q2", "Q3", "diagnosis"], ['a\\"b', "7", "Unknown", gold["diagnosis"]]
    ):
        ids = [t for t, m in zip(r["tokens"], r["mask"]) if r["fields"][m] == name]
        assert value in tok.decode(ids)
    assert r["tokens"][-1] == 151645 and r["fields"][r["mask"][-1]] == "format"


def test_unseen_and_join():
    d = build.ROOT / "data01"
    panel = build.load(d / "panel.json")
    assert [len(panel[k]) for k in ("fit", "hold", "dev")] == [128, 95, 140]
    assert len({k.split("||")[0] for g in panel.values() for k in g}) == 363
    assert {r["i"] for r in build.load(d / "train.json")} == {
        r["i"] for r in build.load(d / "students.json")
    }
    assert all(set(t) == {"task", "i", "prompt"} for t in build.load(d / "hold.json"))
    for a, b in zip(
        build.load(d / "hold.json"), build.load(d / "answers.json"), strict=True
    ):
        assert (a["task"], a["i"]) == (b["task"], b["i"])
