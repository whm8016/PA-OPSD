"""CPU-only: real archived token IDs and a trainable toy causal model. No external calls."""

import ast
import copy
import itertools
import math
import zipfile
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer

from scripts.experiments.tutor_cemask20 import ANCHOR, REFS, ROLL, objective, package
from scripts.experiments.tutor_cemask20.panel import (
    crosscheck,
    derive,
    nearest,
    prefix,
    select,
)
from scripts.experiments.tutor_cemask20.verify import readout, trace_check
from scripts.experiments.tutor_readout20 import DEV, TOK, rows
from scripts.experiments.tutor_readout20.supervision import FIT, raw


@pytest.fixture(scope="module")
def enc():
    return Tokenizer.from_file(str(TOK))


@pytest.fixture(scope="module")
def panels():
    return {arm: derive(arm) for arm in ("mask", "placebo")}


def test_panel(panels):
    (main, detail, m, _), (control, _, c, _) = panels.values()
    assert m["totals"]["n"] == 22012 and m["totals"]["k"] == 21737
    assert (m["affected"], m["totals"]["old"], m["totals"]["outside"]) == (62, 508, 275)
    assert m["totals"]["outside_prefix"] == m["totals"]["old_prefix"] == 0
    assert m["totals"]["outside_in_length"] == 275
    assert m["outside_gradient_share_all"] == pytest.approx(0.01818209449)
    assert m["outside_gradient_share_old"] == pytest.approx(0.837913928)
    assert m["categories"]["outside_earlier"] == {
        "people": 31,
        "mentions": 37,
        "digits": 142,
    }
    assert m["categories"]["outside_tie"] == {
        "people": 33,
        "mentions": 35,
        "digits": 133,
    }
    assert [p["drop"] for p in main[:4]] == [[18, 19, 20, 21], [], [], [16, 17, 18, 19]]
    assert sum(d["k"] for d in detail[:4]) == 732
    assert c["totals"]["k"] == m["totals"]["k"]
    for a, b in zip(main, control, strict=True):
        assert a["gold"] == b["gold"] and a["outside"] == b["outside"]
        assert not set(a["drop"]) & set(b["drop"])
        assert len(a["drop"]) == len(b["drop"])
        assert all(i < len(a["gold"]) - 1 for i in a["drop"] + b["drop"])


def test_no_extra_mask(enc):
    x = rows(FIT)[3]
    x["content"] = "题[5104]和[2402]、[443]，12加12，前次[2403]，又一次【2403】。"
    original = enc.encode(x["content"], add_special_tokens=False)
    gold = original.ids + [151645]
    plan, (_, visible, good), ref = select(x, enc, gold, "mask")
    assert visible == {"2402", "443"} and good == {"443"}
    assert [z["outside"] for z in ref] == [False, False, False, True, True]
    assert "".join(plan["strings"]) == "24032403"
    keep = objective.validate_mask(plan, gold, x["content"], original.offsets)
    assert keep[-1] == 1
    assert (
        enc.decode([g for g, k in zip(gold, keep, strict=True) if k])
        == "题[5104]和[2402]、[443]，12加12，前次[]，又一次【】。"
    )
    assert gold == original.ids + [151645]


def test_ref_shift_and_gold_mismatch(enc):
    x, s, r = rows(FIT)[0], rows(ROLL)[0], rows(REFS / "references.jsonl")[0]
    raw_text = next(
        v["messages"][1]["content"]
        for v in rows(raw / "sft_legacy.jsonl")
        if v["sample_id"] == x["id"]
    )
    plan, card, ref = select(x, enc, s["gold"], "mask")
    crosscheck(x, r, s, card, ref, raw_text)
    for key in ("positions", "digits", "offset", "gradient_norm"):
        shifted = copy.deepcopy(r)
        shifted["refs"][0][key][0] += 1
        with pytest.raises(AssertionError):
            crosscheck(x, shifted, s, card, ref, raw_text)
    corrupt = s["gold"].copy()
    corrupt[plan["drop"][0]] += 1
    with pytest.raises(AssertionError):
        select(x, enc, corrupt, "mask")
    changed = copy.deepcopy(x)
    changed["public"][1]["content"] = changed["public"][1]["content"].replace(
        "[2275]", "[2270]"
    )
    _, card2, ref2 = select(changed, enc, s["gold"], "mask")
    with pytest.raises(AssertionError):
        crosscheck(changed, r, s, card2, ref2, raw_text)
    for defect in (-1, 1, len(s["gold"]) - 1):
        altered = copy.deepcopy(plan)
        altered["outside"] = altered["drop"] = [j + defect for j in plan["drop"]]
        with pytest.raises(AssertionError):
            objective.validate_mask(
                altered, s["gold"], x["content"], enc.encode(x["content"]).offsets
            )


def test_nearest_and_prefix():
    pos = [3, 4, 5, 6]
    candidates = [0, 1, 2, 7, 10, 11]

    def cost(p):
        return sum(abs(a - b) for a, b in zip(pos, p, strict=True))

    assert nearest(pos, candidates) == list(
        min(itertools.combinations(candidates, len(pos)), key=cost)
    )
    assert prefix([1, 2, 3], [1, 2, 9], 2)
    assert not prefix([1, 2, 3], [1, 2], 2)
    assert not prefix([1, 2, 3], [1, 4, 3], 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 10.0, 30.0])
def test_gradient_direction_and_denominator(dtype, scale):
    logits = (
        (torch.randn((18, 259), generator=torch.Generator().manual_seed(111)) * scale)
        .to(dtype)
        .requires_grad_()
    )
    y = logits.detach().argmax(-1)
    y[:12] = torch.arange(12)
    keep = torch.ones(len(y), dtype=torch.long)
    keep[4:8] = 0
    ce, weight = objective.masked_losses(logits, y, keep, "uniform")
    assert weight == 0.5
    per = torch.nn.functional.cross_entropy(logits.float(), y, reduction="none")
    torch.testing.assert_close(ce, 0.5 * per[keep.bool()].mean())
    (ce / 4).backward()
    trace = objective.trace_direct(logits, y.tolist(), keep.tolist(), 4, ce)
    assert trace["ratio"] == 18 / 14 and trace["norm"][4:8] == [0.0] * 4
    assert all(t <= 0 for t in trace["target"])
    assert all(t < 0 for t in trace["target"][:4])
    assert torch.count_nonzero(logits.grad[4:8]) == 0
    with pytest.raises(AssertionError):
        objective.trace_direct(logits, y.tolist(), keep.roll(1).tolist(), 4, ce)
    with pytest.raises(AssertionError):
        objective.trace_direct(logits, y.tolist(), keep.tolist(), 4, ce * 14 / 18)
    grad = logits.grad.detach().clone()
    logits.grad[0].mul_(-1)
    with pytest.raises(AssertionError):
        objective.trace_direct(logits, y.tolist(), keep.tolist(), 4, ce)
    logits.grad.copy_(grad)
    full, _ = objective.masked_losses(logits, y, torch.ones_like(keep), "uniform")
    assert torch.equal(full, 0.5 * per.mean())
    with pytest.raises(AssertionError):
        objective.masked_losses(logits, y, keep, "route")


def subset_code(text, names, state):
    tree = ast.parse(text)
    tree.body = [
        fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name in names
    ]
    assert {fn.name for fn in tree.body} == set(names)
    # Selected functions only, from the hash-pinned local baseline archive.
    exec(compile(tree, "<pinned>", "exec"), state)  # noqa: S102
    return SimpleNamespace(**state)


def test_actual_step_with_toy_causal_logits(enc):
    # Execute the patched step plus pinned causal shift and FKL functions with CPU fixtures.
    x = rows(FIT)[0]
    x["content"] = "之前[2270]，真棒。"
    encoded = enc.encode(x["content"], add_special_tokens=False)
    gold = encoded.ids + [151645]
    plan, _, _ = select(x, enc, gold, "mask")
    keep = objective.validate_mask(plan, gold, x["content"], encoded.offsets)
    toy = SimpleNamespace()
    toy.model = torch.nn.Linear(1, 1, bias=False)
    toy.model.weight.data.fill_(0.7)
    observed = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = toy.model

        def forward(self, input_ids, logits_to_keep, use_cache):
            observed.append(input_ids.tolist()[0])
            last = input_ids[:, -logits_to_keep:].float()
            code = (last % 19 - 9.0) * 0.01
            z = self.layer.weight * (code * 80 + 12)
            return SimpleNamespace(
                logits=torch.nn.functional.pad(z.unsqueeze(-1), (0, 151645))
            )

    class Tok:
        eos_token_id = 151645

        def __call__(self, text, **kwargs):
            assert not kwargs["add_special_tokens"] and kwargs["return_offsets_mapping"]
            return SimpleNamespace(
                input_ids=encoded.ids, offset_mapping=encoded.offsets
            )

        def decode(self, tokens):
            return enc.decode(tokens, skip_special_tokens=False)

    def check(ok, label):
        assert ok, label

    source = ANCHOR / "payload/code.zip"
    with zipfile.ZipFile(source) as zf:

        def get(name):
            return zf.read("scripts/experiments/study_cards/" + name + ".py").decode(
                "utf8"
            )

        op = subset_code(get("content_opsd"), ["logits"], {"torch": torch})
        bridge = subset_code(get("bridge_opd"), ["loss_fn"], {"torch": torch})
    op.ids = lambda tok, m: [7, 6, 3] if m == x["public"] else [4, 2, 1]
    tokens = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 151645]
    bridge.sample = lambda *args: [tokens] * 4
    tr = SimpleNamespace(frozen=lambda model, t, s: torch.zeros((len(s), 151646)))
    stored = {}

    def append(path, d):
        stored.setdefault(path.name, []).append(d)

    def keep_for(a, g, e):
        return objective.validate_mask(plan, g, a["content"], e.offset_mapping)

    state = {
        "torch": torch,
        "op": op,
        "bridge": bridge,
        "tr": tr,
        "check": check,
        "append": append,
        "keep_for": keep_for,
        "trace_direct": objective.trace_direct,
        "masked_losses": objective.masked_losses,
    }
    mod = subset_code(package.patched()[0], ["step", "losses"], state)
    model = Model()
    params = list(model.parameters())
    start = params[0].clone()
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0)
    mod.step(model, Tok(), [x] * 4, "uniform", optimizer, params, ANCHOR, 1)
    assert observed[0] == [7, 6, 3] + gold[:-1]
    assert observed[1] == [7, 6, 3] + tokens[:-1]
    assert stored["steps.jsonl"][0]["updated"] and not torch.equal(params[0], start)
    row = stored["rollouts.jsonl"][0]
    trace = stored["ce_trace.jsonl"][0]
    assert row["keep"] == keep
    check_row = trace_check(row, plan, trace)
    assert check_row["dropped_after"] == 0 and check_row["eos"] > 0
    old = copy.deepcopy(row)
    old["keep"] = old["keep"][1:] + [1]
    with pytest.raises(AssertionError):
        trace_check(old, plan, trace)
    per = torch.tensor([3.0] * 8 + [1.0] * (len(tokens) - 8))
    with torch.no_grad():
        model.layer.weight.copy_(start)
        ys = op.logits(model, [7, 6, 3], tokens)
        expected = (ys.softmax(-1) - 1 / ys.shape[1]) * (0.125 * per / per.sum())[
            :, None
        ]
        assert torch.allclose(
            torch.tensor(row["kl_gradient"]),
            expected.norm(dim=-1),
            rtol=1e-3,
            atol=1e-10,
        )
    assert math.isclose(row["loss"], row["ce"] + 0.5 * row["kl"])


def test_archive_deployment_and_no_fallback(monkeypatch):
    results, history = readout(ANCHOR, rows(DEV), True)
    assert results["n"] == len(history) == 4 and results["cap"] == 4
    monkeypatch.setattr(package, "ROOT", ANCHOR / "payload")
    with pytest.raises(ValueError, match="verified"):
        package.authorize("mask")
