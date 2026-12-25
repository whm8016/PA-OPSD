"""D/E evidence and math, F local correction, G/H paired critique. Based on the verified C payload."""
import hashlib
import json
import math
from pathlib import Path

PARENT = "4744f362d2de46bc41dae450d621c3d867ea0acdbcf3e699c25b6bc7d01b1e08"
BUNDLE = "49f9b7c231b3ba341b541f73a678baa89b69a6d21338a1e2d829a827f2c11658"
FIXED = "e58b739799104563192cf56d022c8293dbf4f5ece8957d33b3741fa9cdf81f26"
SAMPLER = {arm:"default" for arm in "DEFGH"}
if __package__:
    from . import corrections
elif __name__ == "paired_check":
    from scripts.experiments.pi_trial22 import corrections
else:
    import corrections


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def teacher(row, arm, info=None):
    assert arm in SAMPLER
    if arm == "F":
        return None
    full = row["teacher"]
    public = row["public"]
    header = "\n教师备课（不照抄）\n"
    assert full[0] == public[0] and full[1]["content"].startswith(public[1]["content"] + header)
    if arm in "DE":
        label = "学情依据：" if arm == "D" else "数学提示："
        parts = [v for v in full[1]["content"].split(header)[1].splitlines() if v.startswith(label)]
        if not parts:
            assert arm == "D"
            return public
        assert len(parts)==1
        return corrections.private(public,header[1:]+parts[0])
    if info and info["accepted"]:
        return corrections.private(full,info["change"]["note"])
    return full


def _step(net, tok, batch, arm, opt, params, out, number):
    import torch
    from corelearn import ce_value, check_ce
    from prior import forward_kl, traced, check_logits_grad
    from deterministic import fingerprint
    from scripts.experiments.study_cards.plan_a import train as tr

    assert len(batch) == 4
    seed = 42 + (number - 1) * 4
    torch.manual_seed(seed)
    opt.zero_grad(set_to_none=True)
    ps = [tr.op.ids(tok, x["public"]) for x in batch]
    assert max(map(len, ps)) + 320 <= 32768
    samples = tr.bridge.sample(net, tok, ps, 192, False)
    assert net.active_adapter == "default" and all(v.requires_grad for v in params)
    wc = 1. if arm == "F" else .5
    for j, (row, p, s) in enumerate(zip(batch, ps, samples, strict=True)):
        net.train()
        gold = row["full"]
        mask = [1] * len(gold)
        info = None
        if arm in "FGH":
            info, sequence = corrections.revise(net,tok,row,s,arm,(number-1)*4+j)
            if arm == "F":
                if info["accepted"]:
                    gold = sequence
                    mask = [int(k>=info["cut"]) for k in range(len(gold))]
                s = None
            else:
                s = sequence
        cut = info["cut"] if arm in "GH" else 0
        net.train()
        z = traced(tr.op.logits, net, p, gold, "default")
        z.retain_grad()
        labels = torch.as_tensor(gold, device=z.device)
        ce = ce_value(z, labels, mask)
        (wc * ce / 4).backward()
        err, cg = check_ce(z, labels, mask, 4, wc)
        log = dict(i=(number-1)*4+j, id=row["id"], prompt=p, gold=gold, keep=mask,
                   intervention=info, ce=ce.item(), ce_weight=wc, ce_gradient=cg, ce_error=err,
                   tokens=s, sampler=SAMPLER[arm], teacher=None, response=None,
                   kl=None, kl_gradient=[], kl_weight=1.-wc, kl_range=None,
                   loss=wc*ce.item(), input_shift_verified=True,
                   student_offset=len(p)-1, teacher_offset=None)
        if j == 0:
            anchor = (p, gold, z.detach().cpu(), None, None)
        del z, labels, ce
        if arm != "F":
            t = tr.op.ids(tok, teacher(row, arm, info))
            assert (p != t or arm == "D") and 0 < len(s) <= 192 and len(t)+len(s) <= 32768
            ref = traced(tr.frozen, net, t, s, "snapshot")
            assert net.active_adapter == "default" and not ref.requires_grad
            net.train()
            y = traced(tr.op.logits, net, p, s, "default")
            y.retain_grad()
            kl = forward_kl(y, ref, begin=cut)
            (kl * (.5 / 4)).backward()
            kg = y.grad.float().norm(dim=-1).tolist()
            if p == t and number == 1:
                assert torch.equal(y.detach(),ref)
                assert max(kg)<1e-6
                error=0.
            else:
                error=check_logits_grad(y,4,cut,len(s),teacher=ref)
            log.update(kl_error_rel=error, kl_gradient=kg)
            assert kl.item() >= -1e-5
            if p != t or number > 1:
                assert max(log["kl_gradient"]) > 0
            if j == 0:
                anchor = (p, s, y.detach().cpu(), t, ref.detach().cpu())
            log.update(teacher=t, teacher_offset=len(t)-1, kl=kl.item(), kl_range=[cut,len(s)],
                       response=tok.decode(s, skip_special_tokens=True),
                       loss=log["loss"] + .5*kl.item())
            del ref, y, kl
        tr.append(out/"rollouts.jsonl", log)

    assert all(v.grad is not None for v in params)
    assert all(v.grad is None for v in net.parameters() if not v.requires_grad)
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
    assert norm > 0 and opt.param_groups[0]["lr"] == 5e-5
    opt.step()
    assert all(opt.state[v]["step"].item() == number for v in params)
    fp = fingerprint(params) if number == 1 else None
    p, s, before, t, target = anchor
    with torch.no_grad():
        if t is not None:
            assert torch.equal(target, tr.frozen(net, t, s).cpu())
        net.train()
        delta = (before.float() - tr.op.logits(net, p, s).cpu().float()).norm().item()
        assert 0 < delta < math.inf
    tr.append(out/"steps.jsonl", dict(batch=number, seed=seed, examples=4, lr=5e-5,
              grad=norm, updated=True, logit_delta=delta, first_fingerprint=fp,
              teacher_logits_equal=True if t is not None else None))


def run(net, tok, rows, params, parent, out, cfg):
    """Entry called by the unchanged, deterministic core26 device driver."""
    import torch
    from scripts.experiments.study_cards.plan_a import warm, train as tr
    from deterministic import fingerprint
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict

    arm = cfg["arm"]
    assert __debug__ and arm in SAMPLER and cfg["parent"] == PARENT
    assert cfg["sha"]["code.zip"] == BUNDLE and tok.eos_token_id == 151645
    assert len(rows) == len({x["id"] for x in rows}) == (4 if cfg["short"] else 128)
    for row in rows:
        assert set(row) == {"public","teacher","content","id","prediction"}
        teacher(row, arm)
        gold = tok.encode(row["content"], add_special_tokens=False) + [151645]
        assert 1 < len(gold) <= 320 and not {151645,151643}.intersection(gold[:-1])
        row["full"] = gold
    opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.)
    for i in range(0, len(rows), 4):
        _step(net, tok, rows[i:i+4], arm, opt, params, out, i//4+1)
        print(arm, i+4, i//4+1, flush=True)
    norms = warm.audit(net, parent, initial=False)
    net.eval()
    net.save_pretrained(out/"adapter", selected_adapters=["default"])
    with torch.no_grad():
        p, s = tr.op.ids(tok, rows[0]["public"]), rows[0]["full"]
        before = tr.op.logits(net, p, s)
        fp = fingerprint(params)
        saved = load_file(str(out/"adapter/adapter_model.safetensors"))
        assert len(saved) == 392
        params[-1].zero_()
        assert fingerprint(params) != fp
        set_peft_model_state_dict(net, saved, adapter_name="default")
        assert fingerprint(params) == fp and torch.equal(before, tr.op.logits(net, p, s))
        tr.append(out/"reload.jsonl", dict(fingerprint=fp, erased_and_restored=True, logits_equal=True))
    return len(rows)//4, norms


def verify(job):
    """Read-only CPU verification against the pinned cohort and tokenizer, from repo root."""
    from scripts.experiments.expert21 import encode, engine, prompt
    from scripts.experiments.opd_evolution_research.content_deck import ARCH, REFERENCE
    from scripts.experiments.opd_evolution_research.endpoint import measure
    job = Path(job)
    src, dst = job/"payload", job/"result"
    cfg = _read(src/"bind.json")
    arm, short = cfg["arm"], cfg["short"]
    assert __debug__ and arm in SAMPLER and isinstance(short, bool)
    assert cfg["parent"] == PARENT and cfg["sha"]["code.zip"] == BUNDLE
    assert cfg["sha"]["learn.py"] == _sha(Path(__file__))
    assert {"corelearn.py","gpu.py","deterministic.py","prior.py","fit.jsonl","dev.jsonl"} <= set(cfg["sha"])
    assert all(_sha(src/k) == val for k,val in cfg["sha"].items())
    base = Path("outputs/pa_opsd")
    pin = base/"pi_trial22_20261222_r1/probe02/fit.jsonl"
    assert _sha(pin) == FIXED
    fit, dev = _rows(src/"fit.jsonl"), _rows(src/"dev.jsonl")
    assert fit == _rows(pin)[:4 if short else 128] and len(fit) == (4 if short else 128)
    assert dev == _rows(base/"pi_trial22_20261222_r1/probe02/dev.jsonl")[:4 if short else 140]
    assert len(dev) == (4 if short else 140)
    m, init = _read(dst/"done.json"), _read(dst/"initial.json")
    assert m["arm"] == arm and m["short"] == short and m["seed"] == 42 and m["api"] == 0
    assert m["deterministic"] and m["parent"] == PARENT == init["teacher"]
    assert all(init[k] == v for k,v in m["initial"].items()) and init["numel"] == 20185088
    assert m["params"] == init["params"] == m["final"]["params"] == 392
    assert m["initial"] != m["final"] and len(m["norms"]) == 196
    assert all(0 < x["frobenius"] < math.inf for x in m["norms"].values())
    reload, = _rows(dst/"reload.jsonl")
    assert reload["fingerprint"] == m["final"] and reload["erased_and_restored"] and reload["logits_equal"]
    stops = set(init["stops"])
    assert 151645 in stops

    def check_seq(s, text, limit):
        assert 0 < len(s) <= limit and not stops.intersection(s[:-1])
        assert s[-1] in stops or len(s) == limit
        assert engine().decode(s, skip_special_tokens=True) == text

    trace, steps = _rows(dst/"rollouts.jsonl"), _rows(dst/"steps.jsonl")
    assert len(steps) == m["steps"] == len(fit)//4
    for j, v in enumerate(steps):
        assert v["seed"] == 42+4*j and v["examples"] == 4 and v["lr"] == 5e-5
        assert 0 < v["grad"] < math.inf and 0 < v["logit_delta"] < math.inf
        assert v["updated"] and v["batch"] == j+1
        assert v["teacher_logits_equal"] is (None if arm == "F" else True)
    first = steps[0]["first_fingerprint"]
    assert first != m["initial"] and (not short or first == m["final"])
    ce_n = kl_n = kl_nonzero = 0
    for i, (x, z) in enumerate(zip(fit, trace, strict=True)):
        assert z["i"] == i and z["id"] == x["id"] and z["sampler"] == SAMPLER[arm]
        p, g = prompt(x["public"]), encode(x["content"])+[151645]
        assert p == z["prompt"] and z["student_offset"] == len(p)-1 and z["input_shift_verified"]
        mask = [1]*len(g)
        info = z["intervention"]
        cut=0
        if arm in "FGH":
            draft = info["draft"]
            check_seq(draft,info["original"],192)
            assert info["draft_stop"] == (draft[-1] in stops)
            plan = corrections.plan(x,draft,engine().decode,arm)
            assert plan == info["change"]
            if info["accepted"]:
                cut=plan["cut"]
                assert info["cut"]==cut
                if arm=="F":
                    g=draft[:cut]+encode(plan["target"])
                    mask=[int(k>=cut) for k in range(len(g))]
                else:
                    assert z["tokens"]==draft[:cut]+info["suffix"] and info["seed"]==731241+i
                    assert info["rewrite_prompt"]==prompt(corrections.private(x["public"],plan["note"]))+draft[:cut]
            elif arm in "GH":
                assert z["tokens"]==draft and info["cut"]==0
            else:
                assert not plan
        assert g == z["gold"] and z["keep"] == mask and sum(mask)>0
        assert all(v==0 for v,w in zip(z["ce_gradient"],mask,strict=True) if not w)
        assert z["ce_weight"] == (1. if arm == "F" else .5) and z["kl_weight"] == 1.-z["ce_weight"]
        assert len(z["ce_gradient"]) == len(g) and max(z["ce_gradient"]) > 0
        assert all(0 <= v < math.inf for v in z["ce_gradient"]) and 0 <= z["ce_error"] < .012
        ce_n += sum(mask)
        loss = z["ce_weight"]*z["ce"]
        if arm == "F":
            assert z["tokens"] is z["teacher"] is z["kl"] is None and not z["kl_gradient"]
        else:
            t, s = prompt(teacher(x, arm, info)), z["tokens"]
            assert t == z["teacher"] and z["teacher_offset"] == len(t)-1 and (p != t or arm == "D")
            check_seq(s, z["response"], 192)
            assert z["kl_range"] == [cut,len(s)] and len(z["kl_gradient"]) == len(s)
            assert all(0 <= v < math.inf for v in z["kl_gradient"])
            assert z["kl"] >= -1e-5 and (p == t and i < 4 or max(z["kl_gradient"]) > 0)
            assert 0 <= z["kl_error_rel"] < .012 and not any(z["kl_gradient"][:cut])
            kl_n += len(s)-cut
            kl_nonzero += sum(v > 0 for v in z["kl_gradient"])
            loss += .5 * z["kl"]
        assert math.isfinite(loss) and abs(loss-z["loss"]) < 1e-7
    replies = _rows(dst/"responses.jsonl")
    for x,y in zip(dev, replies, strict=True):
        assert x["id"] == y["id"] and x["prediction"] == y["prediction"] and not y["raw"]
        assert y["prompt"] == prompt(x["public"])
        check_seq(y["tokens"],y["content"],cfg["budget"]["limit"])
        assert y["stop"] == (y["tokens"][-1] in stops)
    assert _sha(ARCH/"gold.jsonl") == REFERENCE
    gold = {x["_key"]:x["diagnosis"] for x in _rows(ARCH/"gold.jsonl")}
    diagnosis = measure([gold[x["id"]] for x in replies], [x["prediction"] for x in replies])
    return dict(arm=arm, short=short, sampler=SAMPLER[arm], budget=cfg["budget"], parent=PARENT,
                bind=_sha(src/"bind.json"), init=init["weights_sha256"], step1=first["weights_sha256"],
                final=m["final"]["weights_sha256"], steps=len(steps), seconds=m["seconds"], peak=m["peak"],
                fit=len(fit), n=len(replies), dev=len(replies), ce_tokens=ce_n, kl_tokens=kl_n,
                kl_nonzero=kl_nonzero, modules=len(m["norms"]), reloaded=True, teacher_unchanged=True,
                grad_min=min(x["grad"] for x in steps), delta_min=min(x["logit_delta"] for x in steps),
                ce_err=max(x["ce_error"] for x in trace),
                kl_err_rel=max(x.get("kl_error_rel",0.) for x in trace),
                interventions=sum(bool((x["intervention"] or {}).get("accepted")) for x in trace),
                first_kl=[x["kl"] for x in trace[:4]], truncated=sum(not y["stop"] for y in replies),
                empty=sum(not y["content"].strip() for y in replies), diagnosis_fixed_offline=diagnosis,
                api=0, sha=_sha(dst/"responses.jsonl"), adapter=_sha(dst/"adapter/adapter_model.safetensors"),
                artifacts={x.relative_to(dst).as_posix():_sha(x) for x in sorted(dst.rglob("*")) if x.is_file()})
