"""CPU-only evidence, placement, counterfactual and audit regression tests."""

import json
import shutil
from types import SimpleNamespace

import pytest

from scripts.experiments.tutor_feedback20 import R, read, rows
from scripts.experiments.tutor_feedback20.audit import probe_check, summary
from scripts.experiments.tutor_feedback20.core import (
    ARMS,
    add_notice,
    card_data,
    inspect_claim,
    placement,
    review_chat,
    routing,
)
from scripts.experiments.tutor_feedback20.panel import LocalTokenizer, bind


def example(past=(("24", "正确"), ("15", "错误")), time="2025-03-04T17:20:20.500"):
    c = {"可引用历史": [f"[{n}]\n时间: {time}\n结果: {y}" for n, y in past]}
    user = (
        "当前题\n[19]\n时间: 2025-03-04T17:20:20.501\n学情记录\n"
        + json.dumps(c, ensure_ascii=False)
        + "\n预测诊断：Recall Failure"
    )
    chat = [dict(role="system", content="X"), dict(role="user", content=user)]
    return dict(
        public=chat, teacher=[chat[0], dict(chat[1], content=user + "\nPRIVATE")]
    )


def test_chronology_and_evidence():
    r = example()
    assert card_data(r)[1]["15"] == ["错误"]
    for tie in ["2025-03-04T17:20:20.501", "2025-03-04T17:20:20.502"]:
        with pytest.raises(AssertionError):
            card_data(example(time=tie))
    with pytest.raises(AssertionError):
        card_data(example(past=[("19", "正确")]))
    for data in ([("15", "错误"), ("15", "正确")], [("15", "正确"), ("15", "错误")]):
        c = inspect_claim(example(past=data), "之前在[15]里答对了！")
        assert c["truth"] == "C" and not c["eligible"] and c["positive"] == ["15"]


def test_detector_and_no_private_leak():
    r = example()
    a = inspect_claim(r, "之前在[169]里表现很棒！SENTINEL")
    b = inspect_claim(r, "这道题[19]中你以前[15]题里已经算对了。")
    assert a["eligible"] and b["eligible"]
    assert not inspect_claim(r, "还记得你刚才[15]里没能做对吗？")["eligible"]
    assert not inspect_claim(r, "之前在[15]里遇到了难题。")["eligible"]
    assert not inspect_claim(r, "将[231]作为向量。")["eligible"]
    assert not inspect_claim(r, "当前题[19]中计算。")["eligible"]
    assert not inspect_claim(example(past=[]), "以前[15]做得很好")["eligible"]
    ta = add_notice(r["teacher"], a)
    tb = add_notice(r["teacher"], b)
    assert ta == tb and "169" not in str(ta) and "SENTINEL" not in str(ta)
    assert "PRIVATE" not in str(review_chat(a)) and "SENTINEL" not in str(
        review_chat(a)
    )
    assert "PRIVATE" not in str(r["public"]) and "核对" not in str(r["public"])
    assert routing(a, "A", False)["live"] == "notice"
    assert routing(a, "C", True)["live"] == "notice"
    assert routing(a, "C", True)["checked"] == "baseline"
    assert routing(a, "C", True)["self"] == "baseline"
    assert routing(a, "C", True)["dk_old"] == "dk_old"


def test_first_unreachable_digit_and_closing():
    tok = LocalTokenizer()
    for positive, sampled, delta in [
        ("24", "23", 1),
        ("24", "249", 2),
        ("249", "24", 2),
        ("24", "24", 0),
    ]:
        s = "之前在[" + sampled + "]里做得很棒。"
        c = inspect_claim(example(past=[(positive, "正确")]), s)
        ids = tok.encode("之") + tok.encode(s[1:])
        loc = placement(c, s, ids, tok.encode, tok.decode)
        assert tok.decode(ids[: loc["pos"]]) == "之前在["
        assert loc["branch"] == loc["pos"] + delta
        assert (loc["sample"] in loc["good"]) == (positive == sampled)
    ids = tok.encode("之前在[24]里做得很棒。")
    with pytest.raises(AssertionError):
        placement(c, "sentinel", ids, tok.encode, tok.decode)


def test_128_original_positions():
    fit, dev = bind()
    assert len(fit) == 128 and len(dev) == 140
    cfg = read(R / "probe_smoke01/inputs.json")
    assert cfg["eligible_slots"] == cfg["eligible"] == 30
    assert cfg["old_used"] == 74 and not cfg["old_quote_hits"]


@pytest.mark.parametrize("matched", [False, True])
def test_probe_readback_cpu(tmp_path, monkeypatch, matched):
    import torch
    from scripts.experiments.tutor_feedback20.probe import run

    torch.set_num_threads(1)
    source = (R / ("matched_smoke01" if matched else "probe_smoke01")).resolve()
    p = tmp_path / "payload"
    p.mkdir()
    out = tmp_path / "result"
    out.mkdir()
    shutil.copyfile(source / "cases.jsonl", tmp_path / "cases.jsonl")
    shutil.copyfile(source / "payload/trajectories.jsonl", p / "trajectories.jsonl")
    t = LocalTokenizer()
    tok = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: t.encode(text), decode=t.decode
    )
    active = []
    net = SimpleNamespace(
        eval=lambda: None, set_adapter=active.append, requires_grad_=lambda flag: None
    )

    def logits(net, prompt, response):
        assert active[-1] == "snapshot" and not torch.is_grad_enabled()
        values = torch.zeros((len(response), 152064), dtype=torch.float)
        values[:, 32] = 1
        return values

    def append(path, record):
        with path.open("a", encoding="utf8") as f:
            print(json.dumps(record, ensure_ascii=False), file=f)

    tr = SimpleNamespace(
        op=SimpleNamespace(ids=lambda tok, chat: t.prompt(chat), logits=logits),
        append=append,
    )
    fit = rows(source / "payload/fit.jsonl")
    replay = rows(p / "trajectories.jsonl")
    if matched:
        from scripts.experiments.tutor_feedback20.matched import run
        from scripts.experiments.tutor_feedback20.matched_check import matched_check
        import os

        tok.eos_token_id = 151645
        tok.decode = lambda ids, skip_special_tokens=False: t.decode(
            ids, skip_special_tokens
        )
        net.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
        for name in ["inputs.json", "review_proof.jsonl"]:
            shutil.copyfile(source / name, tmp_path / name)
        for name in ["fit.jsonl", "draft.jsonl", "open_jobs.json", "dk_used.jsonl"]:
            shutil.copyfile(source / "payload" / name, p / name)
        first = rows(source / "review_proof.jsonl")[:4]
        replies = [
            t.encode(a["review_text"] if a["accepted"] else "保留｜无问题") + [151645]
            for a in first
        ]
        tr.generate = lambda net, ps, tok: replies
        before = os.getcwd()
        with monkeypatch.context() as patch:
            patch.chdir(p)
            run(net, tok, tr, fit[:4], replay[:4], out)
        assert os.getcwd() == before
    else:
        run(net, tok, tr, fit[:4], replay[:4], out)
    assert active == ["snapshot", "default"] * (2 if matched else 1)
    report, go = probe_check(tmp_path, dict(n=4, smoke=True))
    assert not go and report["eligible"] == (1 if matched else 2) and report["n"] == 4
    if matched:
        enriched = matched_check(
            tmp_path, dict(n=4, smoke=True, stage="probe", study="matched"), report
        )
        assert not enriched["go_fit"] and enriched["flag_overlap_used"] == 1
    assert report["main"]["live"]["p_next"]["delta"] == 0
    original = rows(out / "probes.jsonl")
    original[0]["tokens"][0] += 1
    (out / "probes.jsonl").write_text("\n".join(map(json.dumps, original)), "utf8")
    with pytest.raises(AssertionError):
        probe_check(tmp_path, dict(n=4, smoke=True))


def test_full_gate_only_when_both_measures_pass():
    def sample(i, success):
        obj = dict(
            qid=str(i % 5),
            truth="A",
            self_decision="C",
            eligible=i < 20,
            slot=True,
            route={a: "baseline" for a in ARMS},
            mean_log={a: 0 for a in ARMS},
        )
        for arm in ARMS:
            change = 0.1 if arm == "live" and i < 20 else 0
            obj[arm] = dict(
                p_next=0.3 + change,
                p_id=0.2 + success * change,
                p_sample=0.5,
                p_actual_id=0.4,
                top_good=0,
            )
        return obj

    stats, ok = summary([sample(i, 1) for i in range(128)], False)
    assert ok and stats["measurable"] == 20 and stats["n"] == 128
    assert not summary([sample(i, -1) for i in range(128)], False)[1]


def test_exact_archived_sampling_and_weights(tmp_path):
    import torch
    from scripts.experiments.tutor_feedback20 import DK
    from scripts.experiments.tutor_feedback20.fit_check import deploy_checks, verify_row
    from scripts.experiments.tutor_feedback20.online import (
        route_after_sampling,
        routed_sample,
    )

    fit, dev = bind()
    stored = rows(DK / "joint01/result/rollouts.jsonl")
    prior = rows(DK / "joint01/result/responses.jsonl")
    t = LocalTokenizer()
    tok = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: t.encode(text), decode=t.decode
    )
    records = []
    guards = []
    tr = SimpleNamespace(
        op=SimpleNamespace(ids=lambda tok, chat: t.prompt(chat)),
        append=lambda path, obj: (
            guards if path.name == "guards.jsonl" else records
        ).append(obj),
    )
    for x, y in zip(fit, stored, strict=True):
        teacher, rec = route_after_sampling(
            tok, tr, None, x, y["prompt"], y["tokens"], "baseline"
        )
        assert teacher == x["teacher"]
        verify_row(y, y, rec, x, t, "baseline")
    assert sum(z["weight"] != 0.5 for z in stored) == 15
    before = [z["teacher"] for z in fit]
    net = torch.nn.Linear(2, 2)
    net.active_adapter = "default"

    def original(net, tok, ps, limit, fixed):
        offset = len(records)
        return [y["tokens"] for y in stored[offset : offset + 4]]

    simulate, past = routed_sample(original, net, tok, tr, fit, tmp_path, "live")
    det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for i in range(0, 128, 4):
            torch.manual_seed(42 + i)
            ps = [y["prompt"] for y in stored[i : i + 4]]
            assert simulate(net, tok, ps, 192, False) == [
                y["tokens"] for y in stored[i : i + 4]
            ]
    finally:
        torch.use_deterministic_algorithms(det)
    assert (
        len(past) == len(records) == 128
        and sum(r["route"] == "notice" for r in records) == 30
    )
    assert [r["teacher"] != v for r, v in zip(fit, before, strict=True)] == [
        z["route"] == "notice" for z in records
    ]
    assert [t.prompt(r["public"]) for r in fit] == [z["prompt"] for z in stored]
    assert len(guards) == 32 and all(z["rng_before"] == z["rng_after"] for z in guards)
    d, counts = deploy_checks(dev, prior, t, tmp_path)
    assert d["correct"] == 111 and abs(d["macro"] - 0.7226831198) < 1e-8
    assert counts["explicit"] == 137 and counts["any_outside"] == 6


def test_packaging_preconditions_reject_missing_probe(tmp_path, monkeypatch):
    from scripts.experiments.tutor_feedback20 import __main__ as cli

    monkeypatch.setattr(cli, "R", tmp_path)
    with pytest.raises(AssertionError):
        cli.gate("fit", True, "live", "sft420")
    with pytest.raises(AssertionError):
        cli.gate("probe", False, "paired", "sft420")
    assert cli.gate("probe", True, "paired", "sft420") == {}
    files = cli.sources("fit")
    assert {
        "gpu.py",
        "runner.py",
        "b0.py",
        "original.py",
        "online.py",
        "core.py",
        "probe.py",
    } == set(files)
    for name, path in files.items():
        compile(path.read_text("utf8"), name, "exec")


@pytest.mark.parametrize("source", ["live", "always", "self", "checked"])
def test_gate_preserves_training_and_rng(source):
    import random
    import numpy as np
    import torch
    from scripts.experiments.tutor_feedback20.online import (
        route_after_sampling,
        rng_signature,
        state_signature,
    )
    from scripts.experiments.tutor_feedback20 import DK

    net = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.1))
    net.active_adapter = "default"
    net.train()
    net[1].eval()
    old = rng_signature([])
    flags = state_signature(net)
    t = LocalTokenizer()
    tok = SimpleNamespace(
        encode=lambda s, add_special_tokens=False: t.encode(s), decode=t.decode
    )
    calls = []

    def independent(net, p, s):
        assert not torch.is_grad_enabled()
        calls.append(p)
        net.eval()
        random.random()
        np.random.random()
        torch.rand(9)
        z = torch.zeros((1, 152064))
        z[0, t.encode("A")[0]] = 1.0
        return z

    tr = SimpleNamespace(
        op=SimpleNamespace(ids=lambda tok, chat: t.prompt(chat)), frozen=independent
    )
    x = rows(DK / "joint01/payload/fit.jsonl")[0]
    sample = rows(DK / "joint01/result/rollouts.jsonl")[0]
    _, record = route_after_sampling(
        tok, tr, net, x, sample["prompt"], sample["tokens"], source
    )
    assert record["route"] == "notice"
    assert len(calls) == int(source in ("self", "checked"))
    assert rng_signature([]) == old and state_signature(net) == flags
