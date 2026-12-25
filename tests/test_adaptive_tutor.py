"""Offline checks. Scripted decision fixtures are never student outcome observations."""

import copy
import os
import socket
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from scripts.experiments.opd_evolution_research.adaptive import (
    bridge,
    loop,
    panel,
    policy,
    review,
    worker,
)
from scripts.experiments.opd_evolution_research.adaptive.__main__ import load, prepare
from scripts.experiments.opd_evolution_research.common import ROOT, rows


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    path = tmp_path_factory.mktemp("locked")
    assert prepare(path)["n"] == 164
    data, refs = load(path)
    return path, data, refs


def test_panel(workspace):
    path, panels, refs = workspace
    assert len(refs) == 560
    info = panel.read(path / "plan.json")
    for r in (1, 2):
        assert info["stats"]["panels"][f"r{r}_confirm"]["exposed"] == 0
        assert all(not x["warm"] for x in panels[f"r{r}_confirm"])
    for key, xs in panels.items():
        for other, ys in panels.items():
            if key != other:
                assert not {x["cluster"] for x in xs} & {
                    q for y in ys for q in [y["cluster"], *y["prior"]]
                }
    assert all(
        set(t) == {"idx", "q", "prompts"} and set(t["prompts"]) == {"P"}
        for t in rows(path / "preview/payload/tasks.jsonl")
    )
    with pytest.raises(AssertionError):
        review.Reviewer(path, "wrong")
    with (path / "samples.jsonl").open("a") as w:
        w.write(" ")
    with pytest.raises(AssertionError):
        load(path)


class Small(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = NS(vocab_size=53)
        self.emb = torch.nn.Embedding(53, 12)
        self.out = torch.nn.Linear(12, 53)

    def forward(self, input_ids, use_cache=False):
        return NS(logits=self.out(self.emb(input_ids).cumsum(dim=1)))


def test_causal_step():
    torch.manual_seed(42)
    net = Small()
    fixed = copy.deepcopy(net).requires_grad_(False)
    old = copy.deepcopy(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=5e-5, weight_decay=0)
    p = [5, 10, 3]
    t = [5, 10, 14, 3]
    y = [7, 8, 9, 2]
    ref = worker.ts.full_logits(fixed, t, y)
    stats, z = worker.backward(net, p, t, y, ref, 0.25)
    assert stats["gradient"]["active"] == 4 and stats["offsets"] == [2, 3]
    check = net(torch.tensor([p + y])).logits[0]
    assert torch.allclose(check[2:6], z) and not torch.allclose(check[1:5], z)
    assert (
        net.emb.weight.grad[2].abs().sum() == 0
        and net.emb.weight.grad[14].abs().sum() == 0
    )
    assert net.emb.weight.grad[9].norm() > 0
    opt.step()
    assert all(
        v.grad is None and torch.equal(v, old[k]) for k, v in fixed.named_parameters()
    )
    drift = (worker.ts.full_logits(net, p, y).detach() - z).abs().max().item()
    assert drift > 0 and torch.equal(worker.ts.full_logits(fixed, t, y), ref)
    print("CPU_KL", stats, "student_logit_drift", drift, "teacher_logit_drift", 0)
    with pytest.raises(AssertionError):
        worker.backward(net, p, t, y, ref.requires_grad_(), 1.0)


class Fixtures:
    def grade(self, text, gold):
        assert gold
        s = int(text[0])
        return {key: s for key in policy.KEYS}, "fixture", None

    def ask(self, system, material):
        if "previous" in material:
            valid = [x for x in material["cases"] if "history" in x["tags"]]
            return {
                "trigger": "history",
                "action": "先核对前后两题的关系"
                if not material["previous"]
                else "请先比较两题的已知条件",
                "except": "没有可用记录时直接从本题提问",
                "evidence": [dict(idx=x["idx"], quote=x["reply"]) for x in valid[:3]],
            }
        if "candidate" in material:
            return dict(
                evidence=[
                    dict(idx=e["idx"], same_error=True, reason="original")
                    for e in material["candidate"]["evidence"]
                ],
                **{
                    k: dict(valid=True, reason=k)
                    for k in ("action", "scope", "privacy")
                },
            )
        return dict(A=[], B=[], reason="fixture")


@pytest.mark.parametrize("mode", ["promote", "rollback", "reject"])
def test_loop(mode, workspace, tmp_path):
    _, sets, refs = workspace
    seen = []

    def backend(name, tasks, jobs, step="forward"):
        seen.append((name, jobs))
        if step != "forward":
            f = tmp_path / name
            f.mkdir()
            p = bridge.package(f, tasks, jobs, step)
            assert (
                panel.read(p / "bind.json")["planned_updates"]
                == len(tasks) * len(jobs) // 4
            )
            for t in tasks:
                q = t["prompts"]
                assert len(q["E"]["ids"]) == len(q["C"]["ids"])
                assert "教学提醒：" not in q["P"]["messages"][1]["content"]
            return {}, {k: dict(weights=name + k) for k in jobs}
        ret = {}
        for a, j in jobs.items():
            if name.endswith("confirm") and a != "B":
                assert j["read"] == "P"
            for t in tasks:
                s = 2
                if a == "E" and mode != "reject":
                    s = 4 if (not name.endswith("confirm") or mode == "promote") else 1
                ret[a, t["idx"]] = f"{s} 仅为自动化测试占位符"
        return ret, {}

    result = loop.cycle(tmp_path, sets, refs, backend, Fixtures())
    assert result["trained"] == (0 if mode == "reject" else 2)
    assert result["accepted"] == (2 if mode == "promote" else 0)
    expected = "r1_fitE" if mode == "promote" else bridge.origin()["weights"]
    assert dict(seen)["r2_source"]["P"]["from"]["weights"] == expected
    if mode != "reject":
        assert dict(seen)["r2_fit"]["F"]["from"]["weights"] == expected
        assert result["history"][1]["short_updates"] == 3
    print("CONTROL_FLOW_ONLY", mode, [x["reason"] for x in result["history"]])


def test_invalid_and_risk():
    f = [dict(idx=i, tags=["mixed"], reply="测试消息需要完整引用") for i in range(4)]
    c = Fixtures().ask(
        "", dict(previous=[], cases=[dict(x, tags=["history"]) for x in f])
    )
    assert policy.validate(c, f, []) == "inapplicable_source"
    c["trigger"] = "mixed"
    assert not policy.validate(c, f, [])
    assert (
        policy.validate(dict(c, action="针对第1101道题目的情况"), f, [])
        == "specific_or_unsafe"
    )
    assert (
        policy.validate(dict(c, evidence=[c["evidence"][0]] * 3), f, [])
        == "unverified_quote"
    )
    for x in f:
        x["cluster"] = str(x["idx"])
    grades = {
        (a, i): {k: 4 if a == "E" else 1 for k in policy.KEYS}
        for a in "PEC"
        for i in range(4)
    }
    assert not policy.decision(f, grades, c, {0: True}, True)["inherited"]
    grades["E", 1] = None
    assert policy.decision(f, grades, c, {}, True)["reason"] == "incomplete_grades"


def test_official_replay():
    with (
        patch.dict(os.environ, PYTHONHASHSEED="0"),
        patch.object(
            socket.socket, "connect", side_effect=AssertionError
        ) as socket_call,
    ):
        j = object.__new__(review.Reviewer)
        j.sc, refs = review.deck.source()
        jobs = {x["request"]: x for x in rows(ROOT / "localfee02/jobs.jsonl")}
        cache = {
            x["request"]: x
            for x in rows(ROOT / "third_grade02/calls.jsonl")
            if x["status"] == 200
        }

        def offline(**kw):
            key = review.deck.digest(kw["messages"])
            return NS(choices=[NS(message=NS(content=cache[key]["raw"]))])

        j.create = offline
        n = 0
        for row in rows(ROOT / "third_grade02/scores.jsonl"):
            x = jobs[row["request"]]
            g = refs[x["index"]]
            assert g["_key"] == x["id"]
            s, why, err = j.grade(x["prediction"], g["content"])
            assert not err and s == row["scores"] and why == row["reason"]
            n += 1
        assert not socket_call.called and n > 0
        print("OFFLINE_CONTENT_REPLAY", n)


@pytest.mark.parametrize("mix", [1.0, 0.35])
def test_cpu_lora_snapshot(tmp_path, monkeypatch, mix):
    """Small random Qwen, same 28 x 7 adapter structure. No downloaded weights."""
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    monkeypatch.syspath_prepend(str(bridge.FROZEN.resolve()))
    import gpu_shared as gs
    import lib

    torch.manual_seed(42)
    torch.set_num_threads(1)
    conf = Qwen2Config(
        vocab_size=80,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=28,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    cfg = LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    net = get_peft_model(Qwen2ForCausalLM(conf), cfg)
    net.add_adapter("snapshot", copy.deepcopy(cfg))
    net.set_adapter("default")
    params = gs.parameters(net, "default")
    fixed = gs.parameters(net, "snapshot")
    with torch.no_grad():
        for k, v in params.items():
            if "lora_B" in k:
                v.normal_(0, 0.01)
            fixed[k.replace(".default.", ".snapshot.")].copy_(v)
    before = gs.signature(net)
    assert gs.signature(net, "snapshot") == before
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    net.enable_input_require_grads()
    opt = torch.optim.AdamW(list(params.values()), lr=5e-5, weight_decay=0)
    start = {k: p.detach().clone() for k, p in params.items()}
    p = [1, 7, 3]
    t = [1, 7, 11, 3]
    net.eval()
    torch.manual_seed(43)
    with torch.no_grad():
        y = net.generate(
            torch.tensor([p]),
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            max_new_tokens=5,
        )[0, len(p) :].tolist()
    ref = worker.target(net, p, t, y, mix)
    net.train()
    stats, z = worker.backward(net, p, t, y, ref, 1.0)
    norm = torch.nn.utils.clip_grad_norm_(
        list(params.values()), 1.0, error_if_nonfinite=True
    ).item()
    opt.step()
    assert all(v.grad is None for v in fixed.values())
    change = lib.delta(net, start)
    assert change["active_products"] == 196 and norm > 0
    assert gs.signature(net) != before == gs.signature(net, "snapshot")
    assert torch.equal(ref, worker.target(net, p, t, y, mix))
    with torch.no_grad():
        drift = (worker.ts.full_logits(net, p, y) - z).abs().max().item()
    assert drift > 0
    print(
        "CPU_RANDOM_QWEN",
        dict(
            layers=28,
            mix=mix,
            active=change["active_products"],
            delta=change["effective_l2"],
            norm=norm,
            tokens=len(y),
            teacher_drift=0,
            student_drift=drift,
            relative=stats["gradient"]["rel"],
        ),
    )


def test_judge_replay_and_unresolved_claim(tmp_path):
    obj = object.__new__(review.Reviewer)
    obj.path = tmp_path
    raw = '{"result":"无网络测试"}'
    opts = dict(
        messages=[], model=review.deck.MODEL, temperature=0, max_completion_tokens=2500
    )

    def mock(**kw):
        assert (
            kw["max_tokens"] == 2500
            and kw["extra_body"]["thinking"]["type"] == "disabled"
        )
        return NS(
            choices=[NS(message=NS(content=raw))],
            usage=NS(model_dump=lambda: {}),
            model=opts["model"],
            id="fixture",
        )

    obj.client = NS(chat=NS(completions=NS(create=mock)))
    with patch.object(socket.socket, "connect", side_effect=AssertionError) as network:
        assert obj.create(**opts).choices[0].message.content == raw
        obj.client = None
        assert obj.create(**opts).choices[0].message.content == raw
        opts["messages"] = [{"role": "user", "content": "模拟中断"}]
        (tmp_path / (review.deck.digest(opts) + ".claim")).touch()
        with pytest.raises(RuntimeError, match="Unresolved"):
            obj.create(**opts)
        assert not network.called


def test_review_checks_correction_separately():
    candidate = dict(evidence=[dict(idx=i) for i in (11, 22, 33)])
    audit = Fixtures().ask("", dict(candidate=candidate))
    assert review.critique_reason(audit, candidate) is None
    assert (
        review.critique_reason(
            dict(valid=False, reason="original analogies wrong"), candidate
        )
        == "incomplete_evidence_review"
    )
    audit["scope"]["valid"] = False
    assert review.critique_reason(audit, candidate) == "rejected_scope"
    audit["evidence"][1]["same_error"] = False
    assert review.critique_reason(audit, candidate) == "insufficient_shared_error"
    audit["evidence"][0]["idx"] = 33
    assert review.critique_reason(audit, candidate) == "incomplete_evidence_review"


def test_empty_is_not_a_rejection(tmp_path):
    j = object.__new__(review.Reviewer)
    j.path = tmp_path

    def truncated(**kw):
        assert kw["max_tokens"] == 8192
        return NS(
            choices=[NS(message=NS(content=""), finish_reason="length")],
            usage=NS(model_dump=lambda: {}),
            model=review.deck.MODEL,
            id="fixture",
        )

    j.client = NS(chat=NS(completions=NS(create=truncated)))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Incomplete provider response"):
            j.ask("fixture", {})
    assert len(list(tmp_path.glob("*.claim"))) == 1
