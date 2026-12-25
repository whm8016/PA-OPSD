"""CPU checks of the exact archived step with tiny synthetic model and mocked generation."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.experiments.feedback21 import live, verify
from scripts.experiments.tutor_harness20.design import tokenizer

TOK = tokenizer()
ROOT = Path("outputs/pa_opsd/tutor_loss20_20261220_r1/b1_fit01")
ROW = verify.rows(ROOT / "payload/fit.jsonl")[0]
END = 151645
STOPS = [END, 151643]


def seq(text):
    return TOK.encode(text, add_special_tokens=False).ids + [END]


DRAFT = seq("看看三个数。先算三加五。之后做乘法。请你试试！")
REVIEW = seq("3|做乘法|应该核对剩余数，改用除法\n2|三加五|这里求差应先做减法")
NEW = seq("上一句要改成除法。你能先找出总数吗？")


def test_cut():
    a, b = [
        live.prepare(TOK, ROW, DRAFT, REVIEW, STOPS, m)
        for m in ("critic", "rewrite_control")
    ]
    assert a["cut"] == b["cut"] == a["parts"][2]["end"]
    assert a["rewrite_prompt"][-a["cut"] :] == DRAFT[: b["cut"]]
    assert "改用除法" in a["note"] and "改用除法" not in b["note"]
    assert a["teacher"] != b["teacher"] and a["review_prompt"] == b["review_prompt"]
    assert a["base_teacher"] == b["base_teacher"]
    z = live.finish(TOK, a, NEW)
    assert z == DRAFT[: a["cut"]] + NEW
    a["rewrite_seed"] = 731241
    roll = {
        "id": a["id"],
        "teacher": a["teacher"],
        "prompt": live.ids(TOK, ROW["public"]),
        "response": live.plain(TOK, z),
        "tokens": z,
        "kl_gradient": [0] * a["cut"] + [1] * len(NEW),
    }
    assert verify.verify_row(TOK, ROW, a, roll, 0, "critic") == a["cut"]
    roll["kl_gradient"][0] = 0.01
    with pytest.raises(AssertionError):
        verify.verify_row(TOK, ROW, a, roll, 0, "critic")


def test_bad_review():
    for review in (
        seq("3|三加五|请用减法试一试"),
        seq("OK"),
        seq("1|不是原句|这是个错误"),
        REVIEW[:-1],
        seq(""),
        seq("2|三加五|<|im_start|>"),
    ):
        a = live.prepare(TOK, ROW, DRAFT, review, STOPS, "critic")
        assert a["route"] == "baseline" and a["teacher"] == a["base_teacher"]
        assert live.finish(TOK, a, []) == DRAFT
    a = live.prepare(TOK, ROW, DRAFT, REVIEW, STOPS, "critic")
    assert (
        live.finish(TOK, a, [END]) == DRAFT
        and not a["cut"]
        and a["route"] == "baseline"
    )
    a = live.prepare(TOK, ROW, DRAFT, REVIEW, STOPS, "sdpo")
    assert a["route"] == "sdpo" and not a["cut"] and a["teacher"] != a["base_teacher"]
    assert live.finish(TOK, a, []) == DRAFT
    long = [seq("5")[0]] * 185 + seq("计算示例")
    a = live.prepare(
        TOK, ROW, long, seq("1|计算示例|这一步做的是加法"), STOPS, "critic"
    )
    assert a["reason"] == "no_budget"


def test_grad():
    for cut in [0, 3]:
        z = torch.randn(7, 128, requires_grad=True)
        t = torch.randn_like(z)
        stats = {"number": 1, "checks": [], "suffix_checks": []}
        live.check_grad(z, t, cut, stats)
        loss = live.suffix_loss(div, z, t, cut)
        (0.125 * loss).backward()
        assert not torch.count_nonzero(z.grad[:cut])
        assert stats["checks"][0] < 1e-5
        assert torch.allclose(
            z.grad[cut:],
            (0.125 / (len(z) - cut)) * (z.softmax(-1) - t.softmax(-1))[cut:],
            atol=1e-7,
        )
        assert t.grad is None


def div(y, t, kind):
    assert kind == "forward_kl"
    return (t.softmax(-1) * (t.log_softmax(-1) - y.log_softmax(-1))).sum(-1).mean()


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Module()
        self.layer.lora_A = torch.nn.ModuleDict(
            {n: torch.nn.Linear(1, 8, bias=False) for n in ["default", "snapshot"]}
        )
        self.set_adapter("default")
        self.generation_config = SimpleNamespace(eos_token_id=STOPS)

    @property
    def lora_A(self):
        return self.layer.lora_A

    def set_adapter(self, which):
        self.active_adapter = which
        for name, layer in self.lora_A.items():
            layer.requires_grad_(name == which)

    def generate(
        self,
        x,
        attention_mask,
        max_new_tokens,
        do_sample,
        pad_token_id,
        use_cache,
        **kw,
    ):
        assert not torch.is_grad_enabled()
        if do_sample:
            assert self.active_adapter == "default" and len(x) == 1
            out = [NEW]
        else:
            assert self.active_adapter == "snapshot" and all(
                not p.requires_grad for p in self.parameters()
            )
            out = [REVIEW, seq("OK"), seq("未知错误"), REVIEW]
        pads = [a + [pad_token_id] * (max(map(len, out)) - len(a)) for a in out]
        return torch.cat([x, torch.tensor(pads)], 1)


def test_rng_restored():
    net = Tiny()
    before = torch.get_rng_state()
    with pytest.raises(ValueError), live.guard(net):
        net.eval()
        net.set_adapter("snapshot")
        torch.rand(2)
        raise ValueError()
    assert (
        net.active_adapter == "default"
        and net.training
        and torch.equal(before, torch.get_rng_state())
    )


def test_128():
    old = verify.rows(ROOT / "result/rollouts.jsonl")
    fit = verify.rows(ROOT / "payload/fit.jsonl")
    assert len(old) == len(fit) == 128
    for r, o in zip(fit, old, strict=True):
        assert live.ids(TOK, r["public"]) == o["prompt"]
        assert live.ids(TOK, r["teacher"]) == o["teacher"]
        assert live.plain(TOK, o["tokens"]) == o["response"]
        plan = live.prepare(TOK, r, o["tokens"], seq("OK"), STOPS, "critic")
        assert plan["teacher"] == plan["base_teacher"] == o["teacher"]
        assert len(plan["review_prompt"]) + 128 < 32768


def import_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("method", sorted(live.METHODS))
def test_train(method, tmp_path, monkeypatch):
    class Tok:
        eos_token_id = END

        def encode(self, text, **kw):
            return TOK.encode(text, **kw)

        def decode(self, tokens, **kw):
            return TOK.decode(tokens, skip_special_tokens=False)

        def __call__(self, text, **kw):
            return SimpleNamespace(input_ids=[1, 2])

    tok = Tok()

    def logits(net, p, s):
        return net.lora_A["default"](torch.ones(len(s), 1))

    def frozen(net, p, s):
        with torch.no_grad():
            return net.lora_A["snapshot"](torch.ones(len(s), 1))

    def append(path, row):
        with path.open("a", encoding="utf8") as f:
            print(json.dumps(row), file=f)

    def check(condition, desc):
        assert condition, desc

    def sample(net, tok, prompts, limit, fixed):
        return [DRAFT] * 4

    def fake_train(model, tok, rows, params, parent, out, arm, smoke):
        opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
        orig.step(model, tok, rows, "uniform", opt, params, out, 1)

    # The archived step constructs tensors for a real vocab, supply compact labels instead.
    tok.eos_token_id = 3
    tr = SimpleNamespace(
        frozen=frozen,
        op=SimpleNamespace(ids=live.ids, logits=logits, divergence=div),
        bridge=SimpleNamespace(sample=sample, loss_fn=None),
        check=check,
        data=None,
        append=append,
    )
    monkeypatch.setitem(
        sys.modules,
        "scripts.experiments.study_cards.plan_a",
        SimpleNamespace(train=tr, warm=None),
    )
    monkeypatch.setitem(sys.modules, "scripts.experiments.study_cards.plan_a.train", tr)
    orig = import_file(ROOT / "payload/original.py", "original")
    orig.train = fake_train
    monkeypatch.setitem(sys.modules, "original", orig)
    monkeypatch.setitem(sys.modules, "live", live)
    impl = import_file(Path(live.__file__).with_name("learn.py"), "test_learn")
    batch = verify.rows(ROOT / "payload/fit.jsonl")[:4]
    net = Tiny()
    teacher = net.lora_A["snapshot"].weight.detach().clone()
    params = list(net.lora_A["default"].parameters())
    monkeypatch.chdir(tmp_path)
    Path("bind.json").write_text(json.dumps({"method": method}))
    det = torch.are_deterministic_algorithms_enabled()
    try:
        impl.train(net, tok, batch, params, None, tmp_path, "joint", True)
    finally:
        torch.use_deterministic_algorithms(det)
    assert torch.equal(teacher, net.lora_A["snapshot"].weight)
    fb = verify.rows(tmp_path / "feedback.jsonl")
    roll = verify.rows(tmp_path / "rollouts.jsonl")
    assert len(fb) == len(roll) == 4
    assert sum(x["route"] == method for x in fb) == 2
    for i, (row, info, a) in enumerate(zip(batch, fb, roll, strict=True)):
        verify.verify_row(tok, row, info, a, i, method)
    s = verify.rows(tmp_path / "supervision.jsonl")[0]
    assert (
        len(s["checks"]) == 4
        and s["student_change"] > 0
        and s["teacher_gradients"] == 0
    )
    assert len(s["suffix_checks"]) == (0 if method == "sdpo" else 2)
