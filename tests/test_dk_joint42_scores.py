"""Offline only, including the gateway replacement and score replay."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from scripts.experiments.dk_joint42 import OLD, R, load, read, rows
from scripts.experiments.dk_joint42.analysis import contrasts, replay
from scripts.experiments.dk_joint42.grade import deck, original, schedule
from scripts.experiments.dk_joint42.replay import compare


def test_offline_budget(tmp_path, monkeypatch):
    class API:
        def create(self, **kw):
            assert kw["response_format"] == {"type": "json_object"}
            raise ConnectionError("mock error")

    msgs = [{"role": "user", "content": "offline"}]
    job = {"pred": "x", "gold": "y", "slot": "left", "key": deck.digest(msgs)}
    jobs = [job, dict(job, slot="right")]
    assert not (tmp_path / "calls").exists()

    class MockGrader:
        @staticmethod
        def GradeConfig(*a):
            return a

        @staticmethod
        def _grade_content_with_gpt(cfg, pred, gold):
            client = sys.modules["openai_helper"]._get_openai_client()
            client.chat.completions.create(
                messages=msgs,
                model=deck.MODEL,
                temperature=0,
                max_completion_tokens=2500,
                response_format={"type": "json_object"},
            )

    monkeypatch.setattr(original, "hidden", lambda: None)
    monkeypatch.setattr(original, "campus_connection", nullcontext)
    monkeypatch.setattr(original.time, "sleep", lambda _: None)
    monkeypatch.setitem(
        sys.modules, "openai_helper", NS(_get_openai_client=lambda: None)
    )
    monkeypatch.setattr(
        original,
        "service",
        lambda: (
            NS(chat=NS(completions=API())),
            NS(model=deck.MODEL, url=deck.GATEWAY),
        ),
    )
    monkeypatch.setattr(deck, "source", lambda: (MockGrader, []))
    original.execute(tmp_path, 3, 1, lambda *_: [("mock", jobs)])
    assert original.budget(tmp_path / "calls") == (3, 1)
    assert len(list((tmp_path / "calls").glob("*.error"))) == 3
    assert all(original.last(j, tmp_path / "calls")["scores"] is None for j in jobs)


def test_no_claim_for_reuse():
    def j(slot, k):
        return {"id": slot[1], "key": k, "slot": slot, "gold": "same"}

    sets = {
        "a": [j("a1", "k"), j("a2", "x"), j("a3", "y")],
        "b": [j("b1", "k"), j("b2", "z"), j("b3", "k")],
    }
    out, m = schedule(
        sets, {("1", "k"): {"origin": "cached"}, ("2", "x"): {"origin": "cached"}}
    )
    assert set(m) == {"a1", "b1", "a2"} and len(out) == 3
    sets["b"][2]["key"] = "y"
    out, m = schedule(sets, {})
    assert len(out) == 4 and all(x["origin"] == "same_request" for x in m.values())


def test_cluster_and_missing():
    _, dev = load()
    z = rows(R / "baseline.jsonl")
    v = contrasts({"a": z, "b": z, "start": z}, dev)
    assert v["pairs"]["b-a"]["mean4"]["tie"] == 140
    assert v["pairs"]["b-a"]["mean4"]["ci"] == [0, 0]
    assert v["pairs"]["b-a"]["no_repeat"]["n"] == 138
    missing = [{"scores": None}] + z[1:]
    v = contrasts({"a": z, "b": missing, "start": z}, dev)
    m = v["pairs"]["b-a"]["mean4"]
    assert m["compared"] == 139 and m["n"] == 140 and m["ci"] is None
    assert m["all_bounds"][1] - m["all_bounds"][0] == pytest.approx(4 / 140)


def test_replay_audit():
    pilot = R / "smoke_a01/result"
    v = rows(R / "a01/first01/first.jsonl")
    assert compare(pilot, v[:4], v[-1])["first_batch_exact"]
    v[1]["kl_gradient"][1] = 0.22
    with pytest.raises(AssertionError):
        compare(pilot, v[:4], v[-1])


def test_real_response_replay(monkeypatch):
    import os

    if os.environ.get("PYTHONHASHSEED") != "0":
        pytest.skip("run with PYTHONHASHSEED=0 for official parser")
    sc, _ = deck.source()
    s = rows(OLD / "content/joint.jsonl")[0]
    x = original.last(s)
    p = max((OLD / "content/calls").glob(s["slot"] + ".*.score"))
    raw = read(p.with_suffix(".json"))
    with patch("socket.socket.connect", side_effect=RuntimeError("offline")):
        assert replay(sc, s, raw) == (x["scores"], x["reason"], x["error"])
        assert replay(sc, dict(s, key=None, pred=""), None)[0] == dict.fromkeys(
            original.KEYS, 1
        )
