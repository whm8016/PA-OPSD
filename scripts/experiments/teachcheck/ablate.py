"""Four paired continuations. Package as learn.py beside core26/gpu.py.

A CE. B joint/public teacher. C joint/verified teacher. D as C with the
rollout sampled by the frozen SFT420 adapter. The learner always updates.
No network, grade calls, or launch operations here.
"""
import hashlib
import json
import math
from pathlib import Path

PARENT = "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008"
BUNDLE = "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e"
FIXED = "df8272bb178451c1940934d53ec2321d996561a720af521b3ff3903101106c40"
SAMPLER = {"A": None, "B": "default", "C": "default", "D": "snapshot"}


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def teacher(row, arm):
    assert arm in SAMPLER
    if arm == "A":
        return None
    if arm == "B":
        return row["public"]
    t = row["teacher"]
    p = row["public"]
    assert len(t) == len(p) == 2 and p[0] == t[0]
    assert t[1]["content"].startswith(p[1]["content"] + "\n教师备课（不照抄）")
    return t


def _sample(model, tok, prompts, arm, sample):
    """bridge.sample(fixed=True) removes the adapter, so never use that switch."""
    sampler = SAMPLER[arm]
    if sampler is None:
        return [None] * len(prompts)
    assert model.active_adapter == "default"
    try:
        if sampler == "snapshot":
            model.set_adapter(sampler)
            model.requires_grad_(False)
            assert not any(p.requires_grad for p in model.parameters())
        assert model.active_adapter == sampler
        return sample(model, tok, prompts, 192, False)
    finally:
        if sampler == "snapshot":
            model.set_adapter("default")


def _check_kl(logits, target):
    """Recompute the forward KL derivative on each rollout, including 1/4 and 1/2.

    On B's initial update Q and P may be identical, so a relative error
    alone is undefined. Bound FP32 reduction noise on an absolute scale
    too, using ||softmax||_2 <= 1 at every position.
    """
    import torch
    n = len(logits)
    assert target.shape == logits.shape and n > 0 and not target.requires_grad
    scale = .5 / (4 * n)
    with torch.no_grad():
        errors, norms = [], []
        actual = logits.grad.float()
        assert torch.isfinite(actual).all()
        for j in range(0, n, 24):
            # Use the mathematical derivative with separately normalized
            # softmaxes. Mixing log_softmax().exp() with softmax() injects
            # a reduction error even when the two logits are identical.
            p = target[j:j+24].float().softmax(-1)
            q = logits[j:j+24].float().softmax(-1)
            expected = (q - p) * scale
            norms.append(expected.norm())
            errors.append((actual[j:j+24] - expected).norm())
        error = torch.stack(errors).norm().item()
        norm = torch.stack(norms).norm().item()
        floor = 64 * torch.finfo(torch.float32).eps * scale * math.sqrt(n)
        assert math.isfinite(norm) and error <= .012 * norm + floor, (error, norm, floor)
        return dict(kl_error_abs=error, kl_expected_norm=norm, kl_floor=floor,
                    kl_gradient=actual.norm(dim=-1).tolist())


def _step(net, tok, batch, arm, opt, params, out, number):
    import torch
    from corelearn import ce_value, check_ce
    from prior import forward_kl, traced
    from deterministic import fingerprint
    from scripts.experiments.study_cards.plan_a import train as tr

    assert len(batch) == 4
    seed = 42 + (number - 1) * 4
    torch.manual_seed(seed)
    opt.zero_grad(set_to_none=True)
    ps = [tr.op.ids(tok, x["public"]) for x in batch]
    assert max(map(len, ps)) + 320 <= 32768
    samples = _sample(net, tok, ps, arm, tr.bridge.sample)
    assert net.active_adapter == "default" and all(v.requires_grad for v in params)
    wc = 1. if arm == "A" else .5
    for j, (row, p, s) in enumerate(zip(batch, ps, samples, strict=True)):
        net.train()
        gold = row["full"]
        mask = [1] * len(gold)
        z = traced(tr.op.logits, net, p, gold, "default")
        z.retain_grad()
        labels = torch.as_tensor(gold, device=z.device)
        ce = ce_value(z, labels, mask)
        (wc * ce / 4).backward()
        err, cg = check_ce(z, labels, mask, 4, wc)
        log = dict(i=(number-1)*4+j, id=row["id"], prompt=p, gold=gold, keep=mask,
                   ce=ce.item(), ce_weight=wc, ce_gradient=cg, ce_error=err,
                   tokens=s, sampler=SAMPLER[arm], teacher=None, response=None,
                   kl=None, kl_gradient=[], kl_weight=1.-wc, kl_range=None,
                   loss=wc*ce.item(), input_shift_verified=True,
                   student_offset=len(p)-1, teacher_offset=None)
        if j == 0:
            anchor = (p, gold, z.detach().cpu(), None, None)
        del z, labels, ce
        if arm != "A":
            t = tr.op.ids(tok, teacher(row, arm))
            assert (p == t) == (arm == "B") and 0 < len(s) <= 192 and len(t)+len(s) <= 32768
            ref = traced(tr.frozen, net, t, s, "snapshot")
            assert net.active_adapter == "default" and not ref.requires_grad
            net.train()
            y = traced(tr.op.logits, net, p, s, "default")
            y.retain_grad()
            kl = forward_kl(y, ref)
            (kl * (.5 / 4)).backward()
            log.update(_check_kl(y, ref))
            assert kl.item() >= -1e-5
            if arm != "B" or number > 1:
                assert max(log["kl_gradient"]) > 0
            if j == 0:
                anchor = (p, s, y.detach().cpu(), t, ref.detach().cpu())
            log.update(teacher=t, teacher_offset=len(t)-1, kl=kl.item(), kl_range=[0,len(s)],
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
    pin = base/"reliable128_20261221_r1/final01/fit.jsonl"
    assert _sha(pin) == FIXED
    fit, dev = _rows(src/"fit.jsonl"), _rows(src/"dev.jsonl")
    assert fit == _rows(pin)[:4 if short else 128] and len(fit) == (4 if short else 128)
    assert dev == _rows(base/"main24_20261221_r1/equal_fit02/payload/dev.jsonl")[:4 if short else 140]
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
        assert v["teacher_logits_equal"] is (None if arm == "A" else True)
    first = steps[0]["first_fingerprint"]
    assert first != m["initial"] and (not short or first == m["final"])
    ce_n = kl_n = kl_nonzero = 0
    for i, (x, z) in enumerate(zip(fit, trace, strict=True)):
        assert z["i"] == i and z["id"] == x["id"] and z["sampler"] == SAMPLER[arm]
        p, g = prompt(x["public"]), encode(x["content"])+[151645]
        assert p == z["prompt"] and z["student_offset"] == len(p)-1 and z["input_shift_verified"]
        assert g == z["gold"] and z["keep"] == [1]*len(g)
        assert z["ce_weight"] == (1. if arm == "A" else .5) and z["kl_weight"] == 1.-z["ce_weight"]
        assert len(z["ce_gradient"]) == len(g) and max(z["ce_gradient"]) > 0
        assert all(0 <= v < math.inf for v in z["ce_gradient"]) and 0 <= z["ce_error"] < .012
        ce_n += len(g)
        loss = z["ce_weight"]*z["ce"]
        if arm == "A":
            assert z["tokens"] is z["teacher"] is z["kl"] is None and not z["kl_gradient"]
        else:
            t, s = prompt(teacher(x, arm)), z["tokens"]
            assert t == z["teacher"] and z["teacher_offset"] == len(t)-1 and (p == t) == (arm == "B")
            check_seq(s, z["response"], 192)
            assert z["kl_range"] == [0,len(s)] and len(z["kl_gradient"]) == len(s)
            assert all(0 <= v < math.inf for v in z["kl_gradient"])
            assert z["kl"] >= -1e-5 and (arm == "B" and i < 4 or max(z["kl_gradient"]) > 0)
            assert math.isclose(z["kl_floor"], 64 * 2**-23 * .125 / math.sqrt(len(s)))
            assert 0 <= z["kl_error_abs"] <= .012 * z["kl_expected_norm"] + z["kl_floor"]
            kl_n += len(s)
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
                kl_err_abs=max(x.get("kl_error_abs",0.) for x in trace),
                first_kl=[x["kl"] for x in trace[:4]], truncated=sum(not y["stop"] for y in replies),
                empty=sum(not y["content"].strip() for y in replies), diagnosis_fixed_offline=diagnosis,
                api=0, sha=_sha(dst/"responses.jsonl"), adapter=_sha(dst/"adapter/adapter_model.safetensors"),
                artifacts={x.relative_to(dst).as_posix():_sha(x) for x in sorted(dst.rglob("*")) if x.is_file()})


def compare(jobs, smoke=None):
    """Four-group checks for short batches, or full runs with their short-batch jobs."""
    assert set(jobs) == set("ABCD")
    proofs = {k:verify(p) for k,p in jobs.items()}
    short = proofs["A"]["short"]
    assert all(v["short"] == short and v["arm"] == k for k,v in proofs.items())
    assert all(all(v[k] == proofs["A"][k] for k in
                   ("budget","init","ce_tokens","diagnosis_fixed_offline")) for v in proofs.values())
    assert proofs["C"]["step1"] == proofs["D"]["step1"] != proofs["B"]["step1"]
    assert short or len({v["final"] for v in proofs.values()}) == 4
    traces = {k:_rows(Path(p)/"result/rollouts.jsonl") for k,p in jobs.items()}
    for i in range(4):
        a,b,c,d = (traces[k][i] for k in "ABCD")
        assert a["ce"] == b["ce"] == c["ce"] == d["ce"]
        assert b["tokens"] == c["tokens"] == d["tokens"] and b["ce_gradient"] == c["ce_gradient"]
        assert {k:v for k,v in c.items() if k!="sampler"} == {k:v for k,v in d.items() if k!="sampler"}
    if smoke is not None:
        assert not short and set(smoke) == set(jobs)
        for k, job in smoke.items():
            prev = verify(job)
            assert prev["short"] and prev["arm"] == k and prev["step1"] == proofs[k]["step1"]
            assert _rows(Path(job)/"result/rollouts.jsonl") == traces[k][:4]
    changed = sum(x["tokens"] != y["tokens"] for x,y in zip(traces["C"],traces["D"],strict=True))
    return dict(short=short, first_batch_equal=True, smoke_reproduced=smoke is not None,
                cd_changed=changed, jobs=proofs)
