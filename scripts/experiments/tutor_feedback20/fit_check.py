"""Verify CE, KL, actual LoRA movement and deployment with fixed diagnosis."""

import math
from collections import Counter
from statistics import fmean

from ..dk_teacher128 import qid
from ..dk_teacher128.evidence import evidence, labels
from ..opd_evolution_research.content_deck import ARCH, REFERENCE
from ..opd_evolution_research.endpoint import measure
from . import BASE, DK, R, lines, rows, sha
from .core import (
    CHOICES,
    add_notice,
    digest,
    inspect_claim,
    placement,
    review_chat,
    routing,
)
from .panel import LocalTokenizer, bind, origins


def verify_row(a, old, record, row, tok, arm):
    assert a["id"] == row["id"] == old["id"] == record["id"]
    assert a["prompt"] == tok.prompt(row["public"]) == old["prompt"]
    assert a["gold"] == tok.encode(row["content"]) + [151645] == old["gold"]
    assert a["keep"] == [1] * len(a["gold"]) == old["keep"]
    assert 0 < len(a["tokens"]) <= 192 and a["response"] == tok.decode(a["tokens"])
    assert a["weight"] == old["weight"] and math.isclose(
        a["weight"], 0.5, rel_tol=0, abs_tol=3e-8
    )
    assert math.isclose(
        a["loss"], a["ce"] + a["weight"] * a["kl"], rel_tol=0, abs_tol=1e-10
    )
    assert all(math.isfinite(a[k]) for k in ("loss", "ce", "kl"))
    for g, t in [("ce_gradient", "gold"), ("kl_gradient", "tokens")]:
        assert len(a[g]) == len(a[t]) and max(a[g]) > 0
        assert all(math.isfinite(v) and v >= 0 for v in a[g])
    assert (
        digest(a["prompt"]) == record["prefix_sha"]
        and digest(a["tokens"]) == record["tokens_sha"]
    )
    c = inspect_claim(row, a["response"])
    assert c == record["claim"]
    loc = placement(c, a["response"], a["tokens"], tok.encode, tok.decode)
    assert loc == record["slot"]
    label = "D"
    if arm in ("self", "checked"):
        z = record["self_review"]
        assert z["prompt"] == tok.prompt(review_chat(c))
        assert z["options"] == [tok.encode(k)[0] for k in CHOICES]
        assert all(math.isfinite(y) for y in z["values"]) and len(z["values"]) == 4
        label = CHOICES[z["values"].index(max(z["values"]))]
        assert label == z["label"]
    else:
        assert record["self_review"] is None
    src = routing(c, label, False)[arm]
    assert src == record["route"]
    expected = (
        row["teacher"]
        if src == "baseline"
        else add_notice(row["teacher"], c, src == "generic")
    )
    assert a["teacher"] == tok.prompt(expected)
    assert digest(a["teacher"]) == record["teacher_sha"]
    assert digest(old["teacher"]) == record["original_teacher_sha"]
    assert (old["teacher"] == a["teacher"]) == (src == "baseline")
    assert old["teacher"] == tok.prompt(row["teacher"])
    value = None
    if c["eligible"] and loc:
        value = a["kl_gradient"][loc["branch"]]
    return value


def deploy_checks(dev, results, tok, job):
    assert sha(ARCH / "gold.jsonl") == REFERENCE
    gold = {x["_key"]: x["diagnosis"] for x in rows(ARCH / "gold.jsonl")}
    previous = rows(DK / "joint01/result/responses.jsonl")[: len(dev)]
    by = origins(True)
    audit = []
    for i, (r, a, old) in enumerate(zip(dev, results, previous, strict=True)):
        assert set(r) == {"id", "public", "prediction"}
        assert r["id"] == a["id"] == old["id"]
        assert r["prediction"] == a["prediction"] == old["prediction"]
        assert a["prompt"] == tok.prompt(r["public"]) == old["prompt"]
        assert len(a["tokens"]) <= 192 and tok.decode(a["tokens"], True) == a["content"]
        assert set(a) == {"id", "prompt", "prediction", "tokens", "content"}
        ev = evidence(r, by[r["id"]])
        assert ev["later"] == 0
        claim = inspect_claim(r, a["content"])
        lab = labels(r, ev, a["content"])
        audit.append(
            dict(
                i=i,
                id=r["id"],
                qid=qid(r),
                cap=len(a["tokens"]) == 192,
                empty=not a["content"].strip(),
                history=lab,
                claim=claim,
                first_ever_correct=claim["truth"] == "C",
                first_outside=claim["truth"] == "A",
                first_wrong_praise=claim["truth"] == "B" and claim["praise"],
                any_outside=bool(lab["outside"]),
                absent_before=bool(lab["absent"]),
                explicit=bool(lab["n"]),
                only_verified_positive=bool(claim["found"])
                and all(k in claim["positive"] for k in claim["found"]),
            )
        )
    # Diagnosis is provided in the deployment message, not predicted by the content LoRA.
    diagnosis = measure(
        [gold[x["id"]] for x in results], [x["prediction"] for x in results]
    )
    assert diagnosis["n"] == len(results)
    if not (job / "deployment.jsonl").exists():
        lines(job / "deployment.jsonl", audit)
    assert rows(job / "deployment.jsonl") == audit
    metrics = {
        k: sum(a[k] for a in audit)
        for k in (
            "cap",
            "empty",
            "first_ever_correct",
            "first_outside",
            "first_wrong_praise",
            "any_outside",
            "absent_before",
            "explicit",
            "only_verified_positive",
        )
    }
    return diagnosis, metrics


def fit_check(job, cfg, done):
    tok = LocalTokenizer()
    fit, dev = bind()
    assert (
        rows(job / "payload/dev.jsonl") == dev
        and rows(job / "payload/fit.jsonl") == fit
    )
    if cfg["smoke"]:
        fit, dev = fit[:4], dev[:4]
    out = job / "result"
    steps = rows(out / "steps.jsonl")
    data = rows(out / "rollouts.jsonl")
    reports = rows(out / "feedback.jsonl")
    stats = rows(out / "supervision.jsonl")
    guards = rows(out / "guards.jsonl")
    assert len(guards) == len(stats)
    for i, g in enumerate(guards):
        assert (
            g["offset"] == 4 * i
            and g["current_adapter"] == "default"
            and g["requires_grad"] == 392
        )
        assert g["mode_and_params_equal"] and g["rng_before"] == g["rng_after"]
        assert g["self_critic"] == (cfg["arm"] in ("self", "checked"))
    answers = rows(out / "responses.jsonl")
    (snapshot,) = rows(out / "snapshot.jsonl")
    assert len(stats) == len(steps) == len(fit) // 4 == done["steps"]
    assert len(data) == len(fit) == len(reports) == cfg["n"] and len(answers) == len(
        dev
    )
    assert (
        done["teacher"] == BASE == snapshot["teacher"]
        and done["student"] == snapshot["student"]
    )
    assert snapshot["rows"] == digest(fit) and snapshot["steps"] == len(steps)
    assert snapshot["reload"] and snapshot["deterministic"] and snapshot["seed"] == 42
    assert len(done["norms"]) == 196 and all(
        math.isfinite(z["frobenius"]) and z["frobenius"] > 0
        for z in done["norms"].values()
    )
    delta = math.sqrt(sum(y["frobenius"] ** 2 for y in done["norms"].values()))
    assert math.isclose(delta, snapshot["student_l2"])
    assert sha(out / "adapter/adapter_model.safetensors") != cfg["student_sha"]
    for i, (s, t) in enumerate(zip(stats, steps, strict=True)):
        assert (
            s["number"] == s["step"] == t["batch"] == i + 1 and s["seed"] == 42 + i * 4
        )
        assert s["deterministic"] and s["method"] == "forward3"
        assert s["teacher_gradients"] == 0 and s["student_tensors"] == 392
        assert (
            s["batch"] == t["active_groups"] == 4
            and s["lr"] == 5e-5
            and s["student_change"] > 0
        )
        assert math.isclose(s["joint_norm"], t["grad"], rel_tol=1e-4) and t["grad"] > 0
        assert s["ce_norm"] > 0 and s["kd_norm"] > 0 and abs(s["cosine"]) <= 1.00001
        assert t["updated"] and t["base_equal"] and t["logit_delta"] > 0
        assert data[4 * i]["kl_gradient"] == t["direct_grad"]
        assert t["tokens"] == sum(len(y["tokens"]) for y in data[4 * i : 4 * i + 4])
    assert len(stats[0]["checks"]) == 4 and max(stats[0]["checks"]) < 0.012
    old = rows(DK / "joint01/result/rollouts.jsonl")[: len(fit)]
    direct = []
    for i, (a, b, c, r) in enumerate(zip(data, old, reports, fit, strict=True)):
        v = verify_row(a, b, c, r, tok, cfg["arm"])
        if v is not None:
            direct.append(v)
        if i < 4 and cfg["student"] == "sft420":
            assert a["tokens"] == b["tokens"] and math.isclose(
                a["ce"], b["ce"], rel_tol=1e-5
            )
            assert all(
                math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-9)
                for x, y in zip(a["ce_gradient"], b["ce_gradient"], strict=True)
            )
            if c["route"] == "baseline":
                assert math.isclose(a["kl"], b["kl"], rel_tol=1e-5)
                assert all(
                    math.isclose(x, y, rel_tol=1e-4, abs_tol=1e-9)
                    for x, y in zip(a["kl_gradient"], b["kl_gradient"], strict=True)
                )
    if cfg["arm"] == "live" and cfg["student"] == "sft420":
        assert direct and max(direct) > 0
        assert any(
            c["route"] == "notice" and a["kl_gradient"] != b["kl_gradient"]
            for a, b, c in zip(data[:4], old[:4], reports[:4], strict=True)
        )
    if not cfg["smoke"]:
        pilot = R / cfg["prereq"]["smoke"] / "result"
        assert data[:4] == rows(pilot / "rollouts.jsonl")
        assert stats[:1] == rows(pilot / "supervision.jsonl")
        assert reports[:4] == rows(pilot / "feedback.jsonl")
    diag, dev_counts = deploy_checks(dev, answers, tok, job)
    return dict(
        train=len(fit),
        dev=len(dev),
        steps=len(steps),
        student=sha(out / "adapter/adapter_model.safetensors"),
        responses=sha(out / "responses.jsonl"),
        teacher=BASE,
        teacher_frozen=True,
        audit_mode_rng_unchanged=len(guards),
        gradient_error=max(stats[0]["checks"]),
        effective_delta=delta,
        mean_ce_grad=fmean(s["ce_norm"] for s in stats),
        mean_kd_grad=fmean(s["kd_norm"] for s in stats),
        mean_cosine=fmean(s["cosine"] for s in stats),
        minimum_gradient=min(t["grad"] for t in steps),
        ce_tokens=sum(len(x["gold"]) for x in data),
        kl_tokens=sum(len(x["tokens"]) for x in data),
        non_exact_half=sum(x["weight"] != 0.5 for x in data),
        route=Counter(r["route"] for r in reports),
        eligible=sum(x["claim"]["eligible"] for x in reports),
        branch_count=len(direct),
        branch_nonzero=sum(v > 0 for v in direct),
        inputs_equal=True,
        diagnosis_fixed_offline=diag,
        dev_counts=dev_counts,
        api=0,
    )
