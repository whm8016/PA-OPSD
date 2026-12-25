"""Exercise replay using only a synthetic local ledger."""

import json
import os
from pathlib import Path

import pytest

from scripts.experiments.factedu import audit, batch, blind


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    root.mkdir()
    prior = tmp_path / "reliable128_20261221_r1/final01/calls.jsonl"
    prior.parent.mkdir(parents=True)
    write(prior, {})
    monkeypatch.setattr(batch, "ROOT", root)
    monkeypatch.setattr(audit, "PRIOR_SHA", batch.sha(prior))
    row = dict(i=1, sid="learner", qid="12", question="几条边？", time="2021-12-01",
               correct=False, history=[], demo="示范", notes="原备课", strategy="引导")
    monkeypatch.setattr(audit.evidence, "build", lambda: [row])
    monkeypatch.setattr(blind, "load_refs", lambda rows: {1: {"demo": "参考示范", "notes": "参考备课"}})
    write(root / "rows.json", [row])
    write(root / "预注册.md", "protocol")
    digest = batch.sha(root / "rows.json")
    write(root / "inputs.json", dict(n=1, q=1, sha=digest, cap=batch.CAP,
                                     protocol=batch.sha(root / "预注册.md")))
    graph = {name: [["原子断言", "T", "+", "正确"]] for name in ("demo", "notes")}
    verdict = {role: dict(L=0, G=1, issues=[]) for role in ("demo", "notes")}
    raw = dict(original=graph, rewrite=dict(event="", title="", bridge="", body="下一问？", plan="计划"),
               verify=graph, blind=dict(A=verdict, B=verdict))
    sources = {p.name: batch.sha(p) for p in Path(batch.__file__).parent.glob("*.py")}
    for j, stage in enumerate(audit.STAGES):
        dest = root / stage
        dest.mkdir()
        work = root / "calls" / f"{stage}_01"
        work.mkdir(parents=True)
        _, messages, parse = next(batch.assemble(stage, [row]))
        write(dest / "prompts.json", [dict(i=1, messages=messages)])
        write(work / "start.json", dict(at=10 * j))
        write(work / "config.json", dict(model=batch.MODEL, url=batch.URL, time=10*j + 1,
                                         cap=batch.CAP, input_sha=digest, console=False, retries=0,
                                         prompt_sha=batch.sha(dest / "prompts.json"), sources=sources))
        text = json.dumps(raw[stage])
        for attempt in range(1, 3 if stage == "original" else 2):
            stem = work / f"001_{attempt}"
            truncated = stage == "original" and attempt == 1
            write(stem.with_suffix(".claim"), dict(
                i=1, start=10*j + 2*attempt, temperature=0, model=batch.MODEL,
                max_tokens=4096 if truncated else 16384, messages=messages,
                response_format=dict(type="json_object"), extra_body=dict(thinking=dict(type="disabled"))))
            choice = dict(finish_reason="length" if truncated else "stop", message=dict(content=text))
            tokens = dict(prompt_tokens=100, completion_tokens=25, total_tokens=125)
            write(stem.with_suffix(".response"), dict(
                model=batch.MODEL, choices=[choice], usage=tokens if stage != "verify" else {}))
            if truncated:
                write(stem.with_suffix(".error"), dict(at=10*j + 3, status=None, error="ValueError"))
        write(dest / "001.json", dict(i=1, attempt=str(stem.relative_to(root)), data=parse(row, text)))
        os.utime(dest / "001.json", (10*j + 8, 10*j + 8))
        write(work / "exit.json", dict(at=10*j + 9, claimed=j + 2, missing=[]))
        if stage == "rewrite":
            write(root / "frozen.json", {"1": batch.sha(dest / "001.json")})
            os.utime(root / "frozen.json", (10*j + 9, 10*j + 9))
    return root


def test_full_replay_and_missing_usage(ledger):
    result = audit.check()
    assert result["complete"] and result["isolated_replays"] == 1
    assert result["valid"] == 4 and result["calls"] == 5 and result["retries"] == 1
    assert result["task_calls"] == 6 and result["missing_usage"] == 1
    assert result["usage"]["total_tokens"] == 500
    original = result["stages"]["original"]
    assert original["status"] == {"length": 1, "valid": 1}
    assert original["seconds"] == 9 and original["failed_usage"]["total_tokens"] == 125
    json.dumps(result)


def test_detect_extra_reference_text(ledger):
    claim = ledger / "calls/rewrite_01/001_1.claim"
    item = batch.read(claim)
    item["messages"][1]["content"] += "参考示范"
    write(claim, item)
    with pytest.raises(ValueError, match="replay mismatch"):
        audit.check()


def test_detect_valid_resampling(ledger):
    work = ledger / "calls/rewrite_01"
    write(work / "001_2.claim", batch.read(work / "001_1.claim"))
    with pytest.raises(ValueError, match="resampled"):
        audit.check()


@pytest.mark.parametrize("target", ["frozen.json", "blind/001.json", "verify/001.json"])
def test_detect_changed_outputs(ledger, target):
    write(ledger / target, {})
    with pytest.raises(ValueError, match="replay mismatch"):
        audit.check()


def test_open_stage_never_claims_completion(ledger):
    (ledger / "calls/blind_01/exit.json").unlink()
    assert not audit.check(partial=True)["complete"]
    with pytest.raises(ValueError, match="incomplete"):
        audit.check()
