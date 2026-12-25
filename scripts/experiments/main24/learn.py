"""Use the archived training step's two prefixes. No opening bonus on new updates."""
import json
from pathlib import Path

import torch


def forward_kl(student, teacher, begin=0, end=None):
    """KL(P_teacher || Q_student), normalized within one reply's selected interval."""
    end = len(student) if end is None else end
    assert teacher.shape == student.shape and student.ndim == 2
    assert 0 <= begin < end <= len(student)
    p = teacher.detach().float().log_softmax(-1)
    q = student.float().log_softmax(-1)
    per_position = (p.exp() * (p - q)).sum(-1)
    return per_position[begin:end].mean()


def validate_coefficient(value):
    # The archived GPU reduction mean(ones(164, dtype=float32)) can be one
    # float32 step below 1.0. Retain its actual coefficient for the replay.
    assert abs(value - 0.5) <= 2**-24, value


@torch.no_grad()
def check_logits_grad(logits, batch, begin, end, *, hard=None, teacher=None, historical=False, weight=0.5):
    """Independently check dL/dlogits including the coefficient and both reductions."""
    assert (hard is None) != (teacher is None)
    observed = logits.grad.float()
    assert torch.isfinite(observed).all()
    assert not observed[:begin].count_nonzero() and not observed[end:].count_nonzero()
    assert not historical or (hard is None and begin==0 and end==len(logits))
    weights = torch.ones(end-begin,device=logits.device)
    if historical:
        weights[:8]=3
    validate_coefficient(weight)
    assert hard is None or weight == 0.5
    weights *= (weight / batch) / weights.sum()
    # Evaluate in fixed chunks without keeping another full vocabulary distribution resident.
    errors, totals = [], []
    for j in range(begin, end, 24):
        k = min(j+24, end)
        p = logits[j:k].detach().float().softmax(-1)
        if hard is not None:
            p[torch.arange(len(p), device=p.device), hard[j:k]] -= 1
            expected = p
        else:
            t = teacher[j:k].detach().float().log_softmax(-1).exp()
            expected = t.sum(-1, keepdim=True) * p - t
        ref = expected * weights[j-begin:k-begin,None]
        errors.append((observed[j:k] - ref).norm())
        totals.append(ref.norm())
    # BF16 logits store the backward result in BF16. Use an L2 ratio over the block.
    err = (torch.stack(errors).norm() / torch.stack(totals).norm().clamp_min(1e-14)).item()
    assert err < 0.012, err
    return err


def traced(fn, model, prompt, response, adapter):
    """Inspect the real model inputs, including the shift, not just the intended ids."""
    seen = []

    def observe(module, args, kwargs):
        assert module.active_adapter == adapter
        assert kwargs["input_ids"].tolist() == [prompt + response[:-1]]
        assert kwargs["logits_to_keep"] == len(response)
        if adapter == "snapshot":
            assert not torch.is_grad_enabled()
            assert all(not p.requires_grad for p in module.parameters())
        seen.append(len(prompt) - 1)

    handle = model.register_forward_pre_hook(observe, with_kwargs=True)
    try:
        y = fn(model, prompt, response)
    finally:
        handle.remove()
    assert seen == [len(prompt)-1] and y.shape[0] == len(response)
    return y


def step(model, tok, rows, arm, opt, params, out, number):
    from original import tr, bridge, op, append, losses

    cfg = json.loads(Path("bind.json").read_text("utf8"))
    mode = cfg["key"]
    assert mode in ("equal", "feedback", "local", "experience", "control") and arm == "uniform"
    historical = mode=="control"
    assert cfg["opening_multiplier"] == (3 if historical else 1) and len(rows) == 4
    if historical:
        assert cfg["backend"]=="local-cuda" and cfg["local"]=="control"
    opt.zero_grad(set_to_none=True)
    ps = [op.ids(tok, x["public"]) for x in rows]
    assert max(map(len, ps)) + 192 <= 32768
    ss = bridge.sample(model, tok, ps, 192, False)
    for i, (x, p, s) in enumerate(zip(rows, ps, ss, strict=True)):
        t = op.ids(tok, x["teacher"])
        assert p != t and len(s) <= 192
        encoded = tok(x["content"], return_offsets_mapping=True, add_special_tokens=False)
        gold = encoded.input_ids + [tok.eos_token_id]
        keep = [1] * len(gold)
        assert max(len(t)+len(s), len(p)+len(gold)) <= 32768
        begin, end, match = 0, len(s), None
        if mode in ("feedback", "local", "experience"):
            from window import locate
            match = locate(x, s, tok)
            if mode == "local" and match:
                begin, end = match["start"], match["end"]
        model.train()
        z = traced(op.logits, model, p, gold, "default")
        z.retain_grad()
        labels = torch.tensor(gold, device=z.device)
        ce, weight = losses(z, labels, torch.tensor(keep, device=z.device), arm)
        validate_coefficient(weight)
        (ce / len(rows)).backward()
        cg = z.grad.float().norm(dim=-1).tolist()
        ce_err = check_logits_grad(z, len(rows), 0, len(gold), hard=labels)
        cev = ce.item()
        del z, ce, labels
        ref = traced(tr.frozen, model, t, s, "snapshot")
        assert model.active_adapter == "default" and not ref.requires_grad
        model.train()
        y = traced(op.logits, model, p, s, "default")
        assert y.requires_grad and ref.shape == y.shape
        y.retain_grad()
        kl = bridge.loss_fn(y, ref, "forward") if historical else forward_kl(y, ref, begin, end)
        (kl * (weight / len(rows))).backward()
        kl_err = check_logits_grad(y, len(rows), begin, end, teacher=ref, historical=historical, weight=weight)
        kg = y.grad.float().norm(dim=-1).tolist()
        assert max(cg) > 0 and max(kg) > 0
        with torch.no_grad():
            legacy_kl = bridge.loss_fn(y, ref, "forward").item()
        if i == 0:
            anchor = (t, p, s, ref.cpu(), y.detach().cpu(), kg)
        append(out / "rollouts.jsonl", dict(
            id=x["id"], prompt=p, teacher=t, tokens=s, response=tok.decode(s),
            gold=gold, keep=keep, ce_gradient=cg, kl_gradient=kg, ce=cev, kl=kl.item(),
            weight=weight, loss=cev + weight * kl.item(), offsets=[len(p)-1,len(t)-1],
            kl_range=[begin,end], legacy_kl_readonly=legacy_kl, match=match,
            ce_error=ce_err, kl_error=kl_err, input_shift_verified=True,
        ))
        del y, ref, kl
    t, p, s, before, student, direct = anchor
    norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True).item()
    assert norm > 0
    opt.step()
    with torch.no_grad():
        assert torch.equal(before, tr.frozen(model,t,s).cpu())
        model.train()
        delta = (student.float() - op.logits(model,p,s).cpu().float()).norm().item()
        assert 0 < delta < float("inf")
    append(out / "steps.jsonl", dict(
        batch=number, active_groups=len(rows), tokens=sum(map(len,ss)), updated=True,
        grad=norm, logit_delta=delta, direct_grad=direct, base_equal=True,
    ))
