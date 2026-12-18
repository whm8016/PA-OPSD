"""CPU checks of actual loss helpers and a descriptive replay of archived, frozen token data."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from ..grounded_opd import run as entry
from ..plan_a import warm
from . import SEED
from .common import checked, data, dump, lines
from .panel import TOKENIZER
from .positions import index_at


class ToyPrefix(torch.nn.Module):
    """Prefix sums allow an independent check of the last input used at each label."""
    def __init__(self):
        super().__init__()
        self.student = torch.nn.Parameter(torch.randn(20, 7) * 0.1)
        self.snapshot = torch.nn.Parameter(self.student.detach().clone(), requires_grad=False)
        self.peft_config = {"default": object(), "snapshot": object()}
        self.active_adapter = "default"

    def set_adapter(self, key):
        self.active_adapter = key
        self.student.requires_grad_(key == "default")
        self.snapshot.requires_grad_(key == "snapshot")

    def forward(self, input_ids, logits_to_keep, use_cache):
        assert not use_cache
        weights = self.student if self.active_adapter == "default" else self.snapshot
        self.last = input_ids.tolist()[0]
        return SimpleNamespace(logits=weights[input_ids].cumsum(1)[:, -logits_to_keep:])


def test_helpers():
    torch.manual_seed(SEED)
    model = ToyPrefix()
    prompt, privileged = [9, 8, 7], [9, 8, 7, 11, 12]
    response = [4, 1, 3, 6, 2, 4, 5, 1, 4, 6, 0]
    n = len(response)
    ref = entry.tr.frozen(model, privileged, response)
    assert model.last == privileged + response[:-1] and not ref.requires_grad
    assert model.active_adapter == "default" and not model.snapshot.requires_grad
    model.train()
    z = entry.op.logits(model, prompt, response)
    assert model.last == prompt + response[:-1] and z.shape == ref.shape == (n, 7)
    for j in range(n):
        torch.testing.assert_close(z[j], model.student[prompt + response[:j]].sum(0))
        torch.testing.assert_close(ref[j], model.snapshot[privileged + response[:j]].sum(0))
    p, t = z.detach().softmax(-1), ref.softmax(-1)
    weight = torch.ones(n)
    weight[:8] = 3
    weight = weight / weight.sum()
    # Deliberately pass a grad-enabled leaf to check the detach inside loss_fn too.
    leaf = ref.detach().clone().requires_grad_()
    value = entry.bridge.loss_fn(z, leaf, "forward")
    g, th = torch.autograd.grad(value, (z, leaf), allow_unused=True, retain_graph=True)
    assert th is None
    torch.testing.assert_close(value, ((t * (t.log()-p.log())).sum(-1)*weight).sum())
    expected = (p - t) * weight[:, None]
    torch.testing.assert_close(g, expected, rtol=1e-5, atol=2e-8)
    targets = torch.tensor(response)
    mask = torch.tensor(entry.panel.target_mask([(x, x+1) for x in range(n-1)], [(1, 3), (6, 7)]))
    rows = []
    for arm in ("uniform", "route"):
        keep = mask if arm == "route" else torch.ones_like(mask)
        ce, kl_weight = entry.losses(z, targets, mask, arm)
        ce_grad = torch.autograd.grad(ce, z, retain_graph=True)[0]
        ce_exact = 0.5 / n * keep[:, None] * (p - torch.nn.functional.one_hot(targets, 7))
        torch.testing.assert_close(ce_grad, ce_exact)
        assert abs(kl_weight - (1 - 0.5 * keep.sum().item()/n)) < 1e-7
        combined = torch.autograd.grad((ce + kl_weight * value) / 4, z, retain_graph=True)[0]
        torch.testing.assert_close(combined, (ce_exact + kl_weight * expected)/4)
        rows.append(dict(arm=arm, keep=keep.tolist(), kl_coefficient=kl_weight, ce=float(ce.detach()),
                         ce_direct_norm=ce_grad.norm(dim=-1).tolist(), combined_norm=combined.norm(dim=-1).tolist()))
    value.backward()
    assert model.snapshot.grad is None and model.student.grad.norm() > 0
    assert torch.equal(model.student, model.snapshot)
    return dict(implementation="CPU toy inputs, official repository helpers, no optimizer",
                prompt=prompt, teacher=privileged, response=response, first_logit=len(prompt)-1,
                last_logit=len(prompt)+n-2, kl=float(value.detach()), position_weights=weight.tolist(),
                kl_direct_norm=g.norm(dim=-1).tolist(), max_error=float((g-expected).abs().max()),
                student_gradient=float(model.student.grad.norm()), teacher_gradient=None,
                training_steps=0, rows=rows)


def run(out, positions, reading):
    assert not torch.cuda.is_available()
    report = test_helpers()
    dump(out/"helper_check.json", report)
    tok = Tokenizer.from_file(str(TOKENIZER))
    archive = data.read_json(checked(positions, "receipt.json"))
    assert archive["bridge"] == data.digest(Path(entry.bridge.__file__))
    tokens = defaultdict(list)
    for t in data.read_jsonl(checked(positions, "tokens.jsonl")):
        tokens[t["i"],t["order"]].append(t)
    scored = {(r["i"], r["order"], r["arm"]):r for r in data.read_jsonl(checked(reading, "paired.jsonl"))}
    samples = data.read_jsonl(checked(positions, "samples.jsonl"))
    probes = []
    for r in samples:
        at = (r["i"], r["order"])
        batch = tokens[at]
        assert len(batch) == r["n"] and [t["pos"] for t in batch] == list(range(len(batch)))
        raw, own = (scored[at+(a,)] for a in ("raw","own"))
        ids = [t["token"] for t in batch]
        body = raw["draft"]
        assert tok.decode(ids) == body
        # We have p_student - p_teacher norms from GPU; no backpropagation through Qwen.
        # For a single row in uniform mode, KL is multiplied by 1/2. No batch scaling here.
        units = sum(t["weight"] for t in batch)
        assert units == len(batch) + 16
        gradients = [0.5*t["weight"]/units*t["own_raw_logit_distance"] for t in batch]
        assert all(g >= 0 for g in gradients)
        info = r["positions"]
        line = dict(i=r["i"], order=r["order"], q=r["q"], raw_fact=bool(raw["fact_ok"]),
                    own_fact=bool(own["fact_ok"]), n=len(ids), first8_l2_squared=sum(x*x for x in gradients[:8]),
                    full_l2_squared=sum(x*x for x in gradients), ref=info["ref"], positions=info)
        if not raw["fact_ok"]:
            # Post-hoc inspection of reviewed, unsupported statements on these particular drafts.
            # No transfer of this marker set to score other data.
            offset = next((body.index(word) for word in ("当时你", "你先找到了") if word in body), None)
            assert offset is not None
            end = min([body.find("。",offset) if "。" in body[offset:] else len(body),body.index("["+r["q"]+"]")])
            if "，而现在" in body[offset:end]:
                end = body.index("，而现在",offset)
            left, right = index_at(tok,ids,body,offset), index_at(tok,ids,body,end-1)+1
            part = batch[left:right]
            assert 8 <= left < right <= info["boundary"]
            line.update(statement=body[offset:end], start_1based=left+1, end_1based=right,
                        student_claim_logp=sum(t["draft_logp_raw"] for t in part),
                        delta_logp={a:sum(t["draft_logp_"+a]-t["draft_logp_raw"] for t in part)
                                    for a in ("math","own","swap")},
                        top_changes=sum(t["argmax_own"]!=t["argmax_raw"] for t in part))
        probes.append(line)
    lines(out/"paired.jsonl", probes)
    failed = [x for x in probes if not x["raw_fact"]]
    result = dict(rows=len(probes), observed_tokens=sum(x["n"] for x in probes), failed=len(failed),
        early8_squared_norm_share=sum(x["first8_l2_squared"] for x in probes)/sum(x["full_l2_squared"] for x in probes),
        estimand="Counterfactual uniform KL contribution, per response logit. No CE or parameter gradients.",
        recovered=sum(x["own_fact"] for x in failed), regressed=sum(x["raw_fact"] and not x["own_fact"] for x in probes),
        positions=[x["start_1based"] for x in failed],
        more_likely={a:sum(x["delta_logp"][a] > 0 for x in failed) for a in ("math","own","swap")},
        code={str(Path(m.__file__).resolve().relative_to(Path.cwd())):data.digest(Path(m.__file__)) for m in
              (entry, entry.tr, entry.op, entry.bridge, warm, entry.panel)}, model_steps=0, api=0)
    dump(out/"results.json", result)
    print(report["max_error"], report["student_gradient"], result)
