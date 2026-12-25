"""Local-only review of direct CE, online FKL, LoRA updates and public outputs."""

import math
import re
from statistics import mean

from tokenizers import Tokenizer

from ..dk_teacher128 import BASE, dump, lines, read, rows, sha
from ..tutor_readout20 import EOS, GOLD, OFFICIAL, TOK, TOUR, measure
from ..tutor_readout20.audit import verify as verify_response
from ..tutor_readout20.history import KEYS, inspect, scope
from ..tutor_readout20.supervision import weights
from . import ANCHOR, ROLL, ROOT
from .package import check_package
from .panel import derive, stats


def save(path, obj):
    writer, reader = (lines, rows) if path.suffix == ".jsonl" else (dump, read)
    if not path.exists():
        writer(path, obj)
    assert reader(path) == obj


def trace_check(row, plan, trace, first=None):
    assert row["id"] == plan["id"] == trace["id"] and row["gold"] == plan["gold"]
    n = len(plan["gold"])
    k = n - len(plan["drop"])
    keep = [int(j not in plan["drop"]) for j in range(n)]
    assert row["keep"] == keep and keep[-1] == 1 and row["gold"][-1] == 151645
    assert (trace["n"], trace["k"], trace["ratio"]) == (n, k, n / k)
    assert 0 <= trace["error"] < 0.012 and trace["norm"] == row["ce_gradient"]
    arrays = [
        trace[key]
        for key in (
            "loss_by_token",
            "target",
            "norm",
            "expected_norm",
            "error_by_token",
            "full_norm",
            "full_target",
        )
    ]
    rounding = 2 * (2**-23) * 0.125 / k
    assert all(len(values) == n for values in arrays)
    for j, (loss, target, actual, expected, err, full, full_target) in enumerate(
        zip(*arrays, strict=True)
    ):
        assert all(
            math.isfinite(z)
            for z in (loss, target, actual, expected, err, full, full_target)
        )
        assert (
            min(loss, actual, expected, err, full) >= 0
            and max(target, full_target) <= 0
        )
        assert (
            abs(actual - expected) <= err + rounding + actual * 1e-5
            and err <= 0.012 * expected + rounding
        )
        # Direct target component can be independently reconstructed from -log p(target).
        sign = math.expm1(-loss) * 0.125
        assert math.isclose(full_target, sign / n, rel_tol=0.006, abs_tol=rounding)
        if keep[j]:
            assert math.isclose(target, sign / k, rel_tol=0.006, abs_tol=rounding)
            assert math.isclose(actual, full * n / k, rel_tol=0.012, abs_tol=rounding)
        else:
            assert actual == target == expected == err == 0
        if first is not None:
            assert math.isclose(
                full, first["ce_gradient"][j], rel_tol=0.012, abs_tol=rounding
            )
    per = trace["loss_by_token"]
    assert math.isclose(
        row["ce"],
        0.5 * sum(x * b for x, b in zip(per, keep, strict=True)) / k,
        rel_tol=1e-5,
        abs_tol=1e-8,
    )
    if first is not None:
        assert all(
            first[name] == row[name]
            for name in (
                "id",
                "gold",
                "prompt",
                "teacher",
                "tokens",
                "response",
                "kl",
                "kl_gradient",
                "weight",
            )
        )
        assert math.isclose(first["ce"], 0.5 * sum(per) / n, rel_tol=1e-5, abs_tol=1e-8)
        if n == k:
            assert first == row
    return {
        "id": row["id"],
        "n": n,
        "k": k,
        "drop": plan["drop"],
        "scale": n / k,
        "error": trace["error"],
        "positive": sum(v > 0 for v in trace["norm"]),
        "negative_target": sum(v < 0 for v in trace["target"]),
        "eos": trace["norm"][-1],
        "eos_target": trace["target"][-1],
        "dropped_before": sum(trace["full_norm"][j] for j in plan["drop"]),
        "dropped_after": sum(trace["norm"][j] for j in plan["drop"]),
        "outside_before": sum(trace["full_norm"][j] for j in plan["outside"]),
        "outside_after": sum(trace["norm"][j] for j in plan["outside"]),
        "before": sum(trace["full_norm"]),
        "after": sum(trace["norm"]),
        "ce_before": 0.5 * sum(per) / n,
        "ce_after": row["ce"],
    }


def train_check(job, b, plans, details):
    z = job / "result"
    config = read(z / "done.json")
    steps = rows(z / "steps.jsonl")
    sup = rows(z / "supervision.jsonl")
    roll = rows(z / "rollouts.jsonl")
    traces = rows(z / "ce_trace.jsonl")
    enc = Tokenizer.from_file(str(TOK))
    n = 4 if b["smoke"] else 128
    assert (
        config["teacher"] == BASE and config["seed"] == 42 and config["params"] == 392
    )
    assert config["smoke"] == b["smoke"] and config["arm"] == "joint"
    assert (
        len(steps) == len(sup) == config["steps"] == n // 4
        and len(roll) == len(traces) == n
    )
    assert len(config["norms"]) == 196
    first = rows(ANCHOR / "result/rollouts.jsonl")
    if not b["smoke"]:
        pilot = ROOT / b["pilot"][0] / "result"
        for key, data, count in (
            ("steps", steps, 1),
            ("supervision", sup, 1),
            ("rollouts", roll, 4),
            ("ce_trace", traces, 4),
        ):
            assert data[:count] == rows(pilot / (key + ".jsonl")), key
    summaries = []
    for i, (row, plan, ref, trace, d) in enumerate(
        zip(roll, plans[:n], rows(ROLL)[:n], traces, details[:n], strict=True)
    ):
        assert all(
            row[key] == ref[key]
            for key in ("id", "prompt", "teacher", "gold", "weight")
        )
        assert row["prompt"] != row["teacher"]
        y = row["tokens"]
        assert 0 < len(y) <= 192 and len(y) == len(row["kl_gradient"])
        assert (len(y) == 192 or y[-1] in EOS) and not EOS.intersection(y[:-1])
        assert enc.decode(y, skip_special_tokens=False) == row["response"]
        assert (
            max(
                len(row["teacher"]) + len(y),
                len(row["prompt"]) + max(len(y), len(row["gold"])),
            )
            <= 32768
        )
        assert min(row["kl_gradient"]) >= 0 and max(row["kl_gradient"]) > 0
        assert all(math.isfinite(v) for v in row["kl_gradient"])
        assert abs(row["weight"] - 0.5) <= 3e-8 and math.isfinite(row["loss"])
        assert abs(row["loss"] - row["ce"] - row["kl"] * row["weight"]) < 1e-10
        effect = trace_check(row, plan, trace, first[i] if i < 4 else None)
        actual = stats(plan, row, d["refs"])
        summaries.append(
            dict(
                **effect,
                ordinal=i + 1,
                online=len(y),
                outside_prefix=actual["outside_prefix"],
                outside_in_length=actual["outside_in_length"],
                dropped_prefix=actual["dropped_prefix"],
                kl=row["kl"],
                weight=row["weight"],
                loss=row["loss"],
                first_logit=len(row["prompt"]) - 1,
                masked_logits=[len(row["prompt"]) - 1 + j for j in plan["drop"]],
            )
        )
    for i, (s, t) in enumerate(zip(sup, steps, strict=True)):
        group = roll[i * 4 : i * 4 + 4]
        assert (
            s["number"] == s["step"] == t["batch"] == i + 1 and s["seed"] == 42 + i * 4
        )
        assert (
            s["method"] == "forward3"
            and s["teacher_gradients"] == 0
            and s["student_tensors"] == 392
        )
        assert (
            s["deterministic"]
            and s["lr"] == 5e-5
            and s["batch"] == t["active_groups"] == 4
        )
        assert (
            t["updated"]
            and t["base_equal"]
            and t["direct_grad"] == group[0]["kl_gradient"]
        )
        assert t["tokens"] == sum(len(x["tokens"]) for x in group)
        assert all(
            0 < v < math.inf
            for v in (
                s["ce_norm"],
                s["kd_norm"],
                s["student_change"],
                t["logit_delta"],
                t["grad"],
            )
        )
        assert abs(s["cosine"]) <= 1.00001
        joint = math.sqrt(
            s["ce_norm"] ** 2
            + s["kd_norm"] ** 2
            + 2 * s["ce_norm"] * s["kd_norm"] * s["cosine"]
        )
        assert math.isclose(s["joint_norm"], joint, rel_tol=1e-6) and math.isclose(
            joint, t["grad"], rel_tol=1e-4
        )
    assert len(sup[0]["checks"]) == 4 and max(sup[0]["checks"]) < 0.012
    assert sup[0]["kd_norm"] == rows(ANCHOR / "result/supervision.jsonl")[0]["kd_norm"]
    updated = weights(z / "adapter", config["norms"])
    assert updated["changed_tensors"] == 392
    if b["smoke"]:
        assert math.isclose(
            sup[0]["student_change"], updated["raw_change_l2"], rel_tol=1e-4
        )
    totals = {
        k: sum(v[k] for v in summaries)
        for k in (
            "n",
            "k",
            "before",
            "after",
            "outside_before",
            "outside_after",
            "dropped_before",
            "dropped_after",
            "outside_prefix",
            "outside_in_length",
            "dropped_prefix",
            "online",
            "positive",
            "negative_target",
        )
    }
    assert totals["dropped_before"] > 0 and totals["dropped_after"] == 0
    assert totals["n"] - totals["k"] == (8 if b["smoke"] else 275)
    assert (totals["outside_after"] == 0) == (b["treatment"] == "mask")
    return {
        "fit": n,
        "steps": n // 4,
        "updates": updated,
        "totals": totals,
        "deterministic": True,
        "teacher": BASE,
        "student": sha(z / "adapter/adapter_model.safetensors"),
        "effective_l2": updated["effective_l2"],
        "first_kl_error": max(sup[0]["checks"]),
        "max_ce_error": max(x["error"] for x in summaries),
        "mean_ce": mean(x["ce_norm"] for x in sup),
        "mean_kd": mean(x["kd_norm"] for x in sup),
        "mean_cosine": mean(x["cosine"] for x in sup),
        "eos_retained": n,
        "eos_positive": sum(v["eos"] > 0 for v in summaries),
        "reload_guard": True,
    }, summaries


def readout(job, dev, smoke):
    output = rows(job / "result/responses.jsonl")
    n = 4 if smoke else 140
    assert len(output) == n
    enc = Tokenizer.from_file(str(TOK))
    evidence = []
    gold = []
    for answer, x, raw, label in zip(
        output, dev[:n], rows(OFFICIAL)[:n], rows(GOLD)[:n], strict=True
    ):
        verify_response(answer, x, enc)
        assert label["_key"] == x["id"] and "教师备课" not in x["public"][1]["content"]
        assert set(x) == {"id", "prediction", "public"}
        gold.append(label["diagnosis"])
        evidence.append(dict(id=x["id"], **inspect(x, scope(x, raw), answer)))
    diagnosis = measure(gold, [answer["prediction"] for answer in output])
    flags = {k: sum(item["flags"][k] for item in evidence) for k in KEYS}
    return {
        "n": n,
        "sha": sha(job / "result/responses.jsonl"),
        "empty": flags["empty"],
        "cap": flags["cap"],
        "flags": flags,
        "diagnosis_fixed_offline": diagnosis,
    }, evidence


def verify(job):
    assert __debug__
    p = job / "payload"
    bind = sha(p / "bind.json")
    assert bind == read(job / "prepared.json")["bind"]
    b = read(p / "bind.json")
    ret = read(job / "returned.json")
    assert ret["exit"] == 0 and ret["archive"] == sha(job / "return.tar")
    assert {
        str(f.relative_to(job)).replace("\\", "/")
        for f in (job / "result").rglob("*")
        if f.is_file()
    } == set(ret["files"])
    assert all(sha(job / f) == v for f, v in ret["files"].items())
    plans, details, summary, dev = derive(b["treatment"])
    assert rows(job / "evidence.jsonl") == details
    check_package(job, plans, summary)
    trained, stats = train_check(job, b, plans, details)
    deployed, history = readout(job, dev, b["smoke"])
    report = dict(
        **trained,
        **deployed,
        api=0,
        passed=True,
        smoke=b["smoke"],
        treatment=b["treatment"],
        method=b["method"],
        bind=bind,
        scope="technical smoke"
        if b["smoke"]
        else "140 public fixed diagnosis, local citation flags only",
    )
    save(job / "ce_audit.jsonl", stats)
    save(job / "dev_history.jsonl", history)
    save(job / "verified.json", report)
    return report


def compare(job, baseline):
    assert re.fullmatch("b0_fit[0-9]+", baseline)
    control = TOUR / baseline
    b = read(control / "verified.json")
    assert b["passed"] and b["key"] == "b0" and b["deterministic"] and b["n"] == 140
    assert (
        b["teacher"] == BASE
        and b["steps"] == 32
        and b["sha"] == sha(control / "result/responses.jsonl")
    )
    cfg = read(control / "payload/bind.json")
    assert (
        cfg["key"] == "b0"
        and cfg["method"] == "forward3"
        and not cfg["smoke"]
        and cfg["parent"] == BASE
    )
    assert cfg["sha"] == read(ANCHOR / "payload/bind.json")["sha"]
    assert all(sha(control / "payload" / f) == h for f, h in cfg["sha"].items())
    receipt = read(control / "returned.json")
    assert receipt["exit"] == 0 and sha(control / "return.tar") == receipt["archive"]
    assert all(sha(control / f) == h for f, h in receipt["files"].items())
    assert rows(control / "result/rollouts.jsonl")[:4] == rows(
        ANCHOR / "result/rollouts.jsonl"
    )
    verified = verify(job)
    assert verified["n"] == 140 and not verified["smoke"]
    ref, base = readout(control, rows(job / "payload/dev.jsonl"), False)
    test = rows(job / "dev_history.jsonl")
    assert ref["diagnosis_fixed_offline"] == verified["diagnosis_fixed_offline"]
    assert [r["id"] for r in base] == [r["id"] for r in test]
    pairs = {}
    for k in KEYS:
        changes = [
            (x["flags"][k], y["flags"][k]) for x, y in zip(base, test, strict=True)
        ]
        pairs[k] = {
            "before": ref["flags"][k],
            "after": verified["flags"][k],
            "lost": changes.count((True, False)),
            "gained": changes.count((False, True)),
        }
    same_gpu = (
        read(control / "device.json")["uuid"] == read(job / "device.json")["uuid"]
        if (control / "device.json").exists() and (job / "device.json").exists()
        else None
    )
    report = {
        "baseline": baseline,
        "before": b["sha"],
        "after": verified["sha"],
        "n": 140,
        "flags": pairs,
        "same_gpu": same_gpu,
        "scope": "Local diagnostic flags only. No semantic or official Content score.",
        "api": 0,
    }
    save(job / ("paired_" + baseline + ".json"), report)
    return report
