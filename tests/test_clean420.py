"""Regression checks on immutable, local materials. Never calls a model."""

import pytest
from scripts.experiments.clean420 import source, edits, textsha
from scripts.experiments.clean420.verify import payload, ts
from scripts.experiments.clean420.blind import key, parse, MODEL
from scripts.experiments.clean420.freeze import versions, crossrecords
import json


@pytest.mark.parametrize(
    "change",
    [
        {"content": "还记得[1117]吗？"},
        {"content": "刚才那道题"},
        {"prediction": "Oracle"},
        {"public": []},
        {"content": "答复\t乱码"},
        {"content": "question_448-image_0"},
        {"content": "<|im_end|>"},
        {"notes": "答案"},
        {"content": ""},
    ],
)
def test_malformed(change):
    old = source()[0]
    with pytest.raises(AssertionError):
        payload(old, {**old, **change})


def test_content_version():
    old = source()[0]
    assert key(old, "甲") != key(old, "乙")
    assert key(old, "甲") != key({**old, "public": []}, "甲")
    assert key(old, "甲") == key({**old, "content": "被隐藏的旧稿"}, "甲")


def test_full_timestamp():
    assert ts("时间: 2021-05-09T02:51:42.465000\n结果: 正确") > ts(
        "时间: 2021-05-09T02:51:42.461000"
    )


def test_stop_only():
    txt = dict(
        history=[],
        slots=["第一空", "第二空"],
        math="复核",
        next="画图",
        issues=["需要裁决"],
    )
    obj = dict(
        model=MODEL,
        choices=[dict(finish_reason="length", message={"content": json.dumps(txt)})],
    )
    with pytest.raises(AssertionError):
        parse(obj)
    obj["choices"][0]["finish_reason"] = "stop"
    assert parse(obj)["issues"] == txt["issues"]


def test_roster_and_lineage():
    past = versions()
    d = edits()
    cross = crossrecords()
    assert len(d) == len(cross) == len(past) == 420
    for i in d:
        assert cross[i]["hash"] in [v["hash"] for v in past[i]]
        assert past[i][-1]["hash"] == textsha(d[i]["content"])
        if cross[i]["verdict"] == "FIX":
            assert cross[i]["hash"] != past[i][-1]["hash"]


def test_prior_cases():
    d = edits()
    assert d[400]["refs"] == ["2277"] and "邮票" not in d[400]["content"]
    assert d[243]["refs"] == ["1117"] and "很快" not in d[243]["content"]
    assert not d[287]["refs"] and "第一次" not in d[287]["content"]
    assert "七边形" not in d[287]["content"]
    for k in (211, 323):
        assert not any(s in d[k]["content"] for s in ("36÷6", "BC是6", "AE垂直于BC"))
    assert all("你列出" not in d[k]["content"] for k in (313, 409))
    assert all("第一个空你应该填" not in x["content"] for x in d.values())


def test_release_and_review():
    from scripts.experiments.clean420 import R, rows, read, sha
    from scripts.experiments.clean420.freeze import load_clean

    root = R / "final02"
    digest = "d97e0b355f680d0711e4e94478d2a3e16573496cb65659831309971881f5ad79"
    assert sha(R / "final01/sft420_clean_v1.jsonl") == digest
    with pytest.raises(AssertionError):
        load_clean(root, "0" * 64)
    data = load_clean(root, digest)
    html = (root / "逐条对照.html").read_text(encoding="utf8")
    roles = [
        rows(root / (k + ".jsonl")) for k in ("review", "evidence", "trace", "changes")
    ]
    for i, (r, v, e, t, c) in enumerate(zip(data, *roles, strict=True), 1):
        assert r["id"] not in html
        assert v["status"] == "pass" and not v["unresolved"] and v["blind"]
        assert e["i"] == t["i"] == c["i"] == v["i"] == i
        assert r["id"] == e["id"] == c["id"] == v["id"]
        assert textsha(r["content"]) == v["hash"] == t["hash"]
        assert r["content"] == c["final"] == "".join(x[2] for x in t["spans"])
        assert all(a["delta_seconds"] > 0 for a in e["chosen"])
        assert t["event_indices"] == [a["index"] for a in e["chosen"]]
        assert sorted(t["rules"]) == ["R" + str(j) for j in range(1, 9)]
    assert not read(root / "stats.json")["pending"]
