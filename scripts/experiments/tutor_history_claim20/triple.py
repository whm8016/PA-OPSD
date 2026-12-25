"""Independent local comparison of raw B0, live and always logs."""

import math
import re
import shutil
import sys
from collections import Counter
from statistics import mean

from . import live as L
from .live import (
    BASE,
    CR,
    TOK,
    B,
    C,
    Tokenizer,
    change,
    dump,
    fingerprint,
    lines,
    raw,
    read,
    rows,
    sha,
    signals,
)

A = CR / "always01"
P = CR / "live_b0check02"
ARMS = {"b0": B, "live": C, "always": A}
PAIRS = [("b0", "live"), ("b0", "always"), ("live", "always")]


def confirm():
    assert sha(L.__file__) == sha(P / "live.py")
    assert all(sha(P / k) == v for k, v in read(P / "verified.json")["files"].items())
    previous, training, public = L.audit()
    assert (
        previous == read(P / "summary.json")
        and training == rows(P / "train.jsonl")
        and public == rows(P / "public.jsonl")
    )
    ab = read(A / "payload/bind.json")
    cb = read(C / "payload/bind.json")
    assert (A / "verified.json").is_file()
    assert ab["arm"] == "always" and ab["tag"] == "always01" and not ab["smoke"]
    assert ab["student_sha"] == ab["parent"] == BASE
    assert {k for k in set(ab) | set(cb) if ab.get(k) != cb.get(k)} == {
        "tag",
        "arm",
        "prereq",
    }
    assert all(sha(A / "payload" / k) == v for k, v in ab["sha"].items())
    ret = read(A / "returned.json")
    assert ret["exit"] == 0 and sha(A / "return.tar") == ret["archive"]
    assert all(sha(A / k) == v for k, v in ret["files"].items())
    done = read(A / "result/done.json")
    assert done["arm"] == "always" and done["bind"] == sha(A / "payload/bind.json")
    assert (
        done["verified_base"] == ab["revision"]
        and done["teacher"] == done["student"] == BASE
    )
    assert (
        done["seed"] == 42
        and done["steps"] == 32
        and done["params"] == 392
        and done["n"] == 128
        and done["api"] == 0
        and not done["smoke"]
    )
    assert (
        done["torch"] == previous["live"]["torch"]
        and done["gpu"] == previous["live"]["gpu"]
    )
    assert len(done["norms"]) == 196 and all(
        t["frobenius"] > 0 for t in done["norms"].values()
    )
    change_l2 = math.sqrt(sum(t["frobenius"] ** 2 for t in done["norms"].values()))
    guard, steps, sup = [raw(A, f) for f in ("guards", "steps", "supervision")]
    assert len(steps) == len(guard) == len(sup) == 32
    for i, (g, s, u) in enumerate(zip(guard, steps, sup, strict=True)):
        assert (
            g["mode_and_params_equal"]
            and g["offset"] == 4 * i
            and g["rng_before"] == g["rng_after"]
        )
        assert (
            g["current_adapter"] == "default"
            and g["requires_grad"] == 392
            and not g["self_critic"]
        )
        assert (
            s["batch"] == u["step"] == u["number"] == i + 1
            and s["active_groups"] == u["batch"] == 4
        )
        assert (
            u["seed"] == 42 + 4 * i
            and u["method"] == "forward3"
            and u["lr"] == 0.00005
            and u["deterministic"]
        )
        assert u["student_tensors"] == 392 and u["teacher_gradients"] == 0
        assert (
            s["updated"] and s["grad"] > 0 and s["logit_delta"] > 0 and s["base_equal"]
        )
        assert all(
            u[k] > 0 for k in ("ce_norm", "kd_norm", "joint_norm", "student_change")
        )
    assert len(sup[0]["checks"]) == 4 and max(sup[0]["checks"]) < 0.012
    weight = sha(A / "result/adapter/adapter_model.safetensors")
    assert (
        len(
            {BASE, previous["baseline"]["weights"], previous["live"]["weights"], weight}
        )
        == 4
    )
    previous["always"] = {
        "weights": weight,
        "archive": ret["archive"],
        "receipt": sha(A / "verified.json"),
        "student_delta": change_l2,
        "gradient_first": max(sup[0]["checks"]),
        "min_update": min(r["student_change"] for r in sup),
        "min_kl_grad": min(r["kd_norm"] for r in sup),
        "bind": done["bind"],
        "steps": done["steps"],
        "gpu": done["gpu"],
        "torch": done["torch"],
    }
    fit = rows(A / "payload/fit.jsonl")
    (snapshot,) = raw(A, "snapshot")
    assert snapshot["teacher"] == snapshot["student"] == BASE and snapshot[
        "rows"
    ] == fingerprint(fit)
    assert (
        snapshot["reload"]
        and snapshot["deterministic"]
        and snapshot["steps"] == 32
        and snapshot["seed"] == 42
    )
    assert math.isclose(snapshot["student_l2"], change_l2)
    return previous, fit, training, public


def audit():
    prev, fit, training, public = confirm()
    tok = Tokenizer.from_file(str(TOK))

    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    def dec(ids):
        return tok.decode(ids, skip_special_tokens=False)

    fitlog = {k: raw(d, "rollouts") for k, d in ARMS.items()}
    record = raw(A, "feedback")
    assert len(record) == len(fit) == len(training) == 128
    for i, (x, t, r) in enumerate(zip(fit, training, record, strict=True)):
        b, c, a = [fitlog[k][i] for k in ARMS]
        assert len({a["id"], b["id"], x["id"], c["id"], r["id"], t["id"]}) == 1
        assert (
            a["prompt"] == b["prompt"] == c["prompt"]
            and a["gold"] == b["gold"] == c["gold"]
            and a["keep"] == b["keep"] == c["keep"]
        )
        assert a["response"] == dec(a["tokens"]) and 0 < len(a["tokens"]) <= 192
        assert (
            fingerprint(a["prompt"]) == r["prefix_sha"]
            and fingerprint(a["tokens"]) == r["tokens_sha"]
        )
        assert r["self_review"] is None and a["weight"] == c["weight"] == b["weight"]
        assert math.isclose(
            a["loss"], a["ce"] + a["weight"] * a["kl"], abs_tol=1e-10, rel_tol=0
        )
        for field, name in [("ce_gradient", "gold"), ("kl_gradient", "tokens")]:
            assert (
                len(a[field]) == len(a[name])
                and max(a[field]) > 0
                and all(math.isfinite(g) and g >= 0 for g in a[field])
            )
        s = signals(x, a["response"])
        for k in ("status", "qid", "found", "positive"):
            assert s[k] == r["claim"][k]
        assert (
            s["trigger"] == r["claim"]["eligible"] and s["first"] == r["claim"]["truth"]
        )
        add = bool(s["positive"])
        assert r["route"] == ("notice" if add else "baseline")
        assert fingerprint(b["teacher"]) == r["original_teacher_sha"]
        assert fingerprint(a["teacher"]) == r["teacher_sha"]
        if add:
            choices = "、".join("[" + q + "]" for q in s["positive"])
            msg = (
                "\n旧题核对。若要回顾学生答对的题，只可引用"
                + choices
                + "。没有合适的例子就直接讲本题。不把错题称为成功经验，不猜学生的解法，不提核对过程。"
            )
            u, v = x["teacher"]
            assert a["teacher"] == enc(
                "<|im_start|>system\n"
                + u["content"]
                + "<|im_end|>\n<|im_start|>user\n"
                + v["content"]
                + msg
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
        else:
            assert a["teacher"] == b["teacher"]
        assert (a["teacher"] == c["teacher"]) == (add == t["actual_trigger"])
        slot = r["slot"]
        branch = None
        if s["any_ref"] and add:
            assert slot
            selected = s["found"][0]
            actual = enc(selected + "]")
            alts = {k: enc(k + "]") for k in s["positive"]}
            pos = slot["pos"]
            before = dec(a["tokens"][:pos])
            assert before.endswith("[") and a["response"].startswith(
                before + selected + "]"
            )
            assert (
                slot["actual"] == a["tokens"][pos : pos + len(actual)] == actual
                and slot["alternative"] == alts
            )
            j = (
                0
                if selected in alts
                else next(
                    j
                    for j in range(len(actual))
                    if not any(q[: j + 1] == actual[: j + 1] for q in alts.values())
                )
            )
            branch = pos + j
            assert branch == slot["branch"] and slot["prefix_sha"] == fingerprint(
                a["tokens"][:branch]
            )
            assert slot["good"] == sorted(
                {q[j] for q in alts.values() if q[:j] == actual[:j]}
            )
            assert slot["sample"] == actual[j] and (slot["sample"] in slot["good"]) == (
                selected in alts
            )
        else:
            assert slot is None
        for span in t["demonstration"]["outside"]:
            digits = span["slots"]
            span["always_ce"] = [a["ce_gradient"][j] for j in digits]
            span["same_always_prefix"] = (
                a["gold"][: digits[0]] == a["tokens"][: digits[0]]
            )
        t["always"] = {
            "first": s["first"],
            "branches": s["branches"],
            "would_trigger": s["trigger"],
            "notice": add,
            "branch": branch,
            "kl": a["kl_gradient"][branch] if branch is not None else None,
            "same_live_rollout": c["tokens"] == a["tokens"],
            "same_b0_rollout": b["tokens"] == a["tokens"],
            "same_live_teacher": c["teacher"] == a["teacher"],
        }
        if i < 4:
            for field in ["tokens", "prompt", "ce_gradient", "ce", "candidate", "gold"]:
                assert a[field] == b[field] == c[field]
            assert branch is not None and all(
                a["tokens"][:branch] == z["tokens"][:branch] for z in [b, c]
            )
            assert a["kl_gradient"] != b["kl_gradient"]
            assert (a["kl_gradient"] == c["kl_gradient"]) == t["actual_trigger"]
            t["always"]["all_first"] = {
                k: fitlog[k][i]["kl_gradient"][branch] for k in ARMS
            }
    dev = rows(A / "payload/dev.jsonl")
    responses = {k: raw(d, "responses") for k, d in ARMS.items()}
    assert all(len(v) == len(dev) == len(public) == 140 for v in responses.values())
    pairs = {p + "_" + q: [] for p, q in PAIRS}
    for i, (x, z) in enumerate(zip(dev, public, strict=True)):
        b, c, a = [responses[k][i] for k in ARMS]
        assert z["id"] == x["id"] == a["id"] == b["id"] == c["id"]
        assert x["prediction"] == a["prediction"] == b["prediction"] == c["prediction"]
        assert (
            a["prompt"] == c["prompt"] == b["prompt"]
            and fingerprint(a["prompt"]) == z["both_prompt"]
        )
        ids = a["tokens"]
        assert (
            len(ids) <= 192
            and tok.decode(ids, skip_special_tokens=True) == a["content"]
        )
        assert not set(ids[:-1]) & {151645, 151643}
        z["always"] = dict(
            **signals(x, a["content"]),
            content=a["content"],
            empty=not a["content"].strip(),
            length=len(ids),
            capped=len(ids) == 192 and ids[-1] not in {151645, 151643},
        )
        for k in ARMS:
            m = z[k]
            m["outside_or_praise"] = m["outside"] or m["after_wrong"]
            m["outside_or_any_wrong"] = m["outside"] or m["within_wrong"]
            m["prefix_or_praise"] = m["after_wrong"] or m["before_wrong"]
        z["matched"] = {}
        for p, q in PAIRS:
            n = p + "_" + q
            u, v = responses[p][i]["tokens"], responses[q][i]["tokens"]
            z["matched"][n] = {
                "full": z[p]["content"] == z[q]["content"],
                "tokens": u == v,
                "first8": u[:8] == v[:8],
                "refs": z[p]["found"] == z[q]["found"],
            }
            pairs[n].append({"qid": z["qid"], "b0": z[p], "live": z[q]})
    fields = list(prev["changes"]) + [
        "outside_or_praise",
        "outside_or_any_wrong",
        "prefix_or_praise",
    ]
    comparisons = {n: {k: change(z, k) for k in fields} for n, z in pairs.items()}
    assert all(v == comparisons["b0_live"][k] for k, v in prev["changes"].items())
    ref = [t["always"] for t in training if t["always"]["branch"] is not None]
    gates = [z for z in ref if z["would_trigger"]]
    ce = [z for t in training for z in t["demonstration"]["outside"]]
    summary = {
        "models": {
            "b0": prev["baseline"],
            "live": prev["live"],
            "always": prev["always"],
        },
        "comparisons": comparisons,
        "seed": 42,
        "reps": 10000,
        "fit": 128,
        "dev": 140,
        "dev_questions": prev["dev_questions"],
        "fit_questions": prev["fit_questions"],
        "notices": {
            "b0": 0,
            "live": prev["matched"],
            "always": sum(t["always"]["notice"] for t in training),
        },
        "rules": {
            "b0": prev["baseline_would_trigger"],
            "live": prev["matched"],
            "always": len(gates),
        },
        "exposures": {
            "b0": 0,
            "live": prev["steps_touched"],
            "always": len({t["i"] // 4 for t in training if t["always"]["notice"]}),
        },
        "first_batch": [
            {"i": t["i"], "pos": t["always"]["branch"], "kl": t["always"]["all_first"]}
            for t in training[:4]
        ],
        "train_identical": {
            "b0_live": prev["equal_rollout"],
            "b0_always": sum(t["always"]["same_b0_rollout"] for t in training),
            "live_always": sum(t["always"]["same_live_rollout"] for t in training),
        },
        "same_live_teacher": sum(t["always"]["same_live_teacher"] for t in training),
        "classes": dict(
            Counter(t["always"]["first"] for t in training if t["always"]["notice"])
        ),
        "exempt": [t["i"] for t in training if not t["always"]["notice"]],
        "added_notices": dict(
            Counter(
                t["always"]["first"]
                for t in training
                if t["always"]["notice"] and not t["always"]["would_trigger"]
            )
        ),
        "always_slots": len(ref),
        "positive_derivative": sum(t["kl"] > 0 for t in ref),
        "always_targets": len(gates),
        "targets_nonzero": sum(t["kl"] > 0 for t in gates),
        "targets_early": sum(t["branch"] < 8 for t in gates),
        "repeated_rules": sum(
            t["actual_trigger"] and t["always"]["would_trigger"] for t in training
        ),
        "outside_ce": prev["ce_readout"],
        "always_nonzero_digits": sum(g > 0 for z in ce for g in z["always_ce"]),
        "always_same_ce_prefix": sum(z["same_always_prefix"] for z in ce),
        "always_with_ce_outside": sum(
            t["always"]["notice"] and bool(t["demonstration"]["outside"])
            for t in training
        ),
        "always_order_changed": sum(
            t["positive"] != t["demonstration"]["orig_allowed"]
            for t in training
            if t["always"]["notice"]
        ),
        "same": {
            n: {
                k: sum(z["matched"][n][k] for z in public)
                for k in ["full", "tokens", "first8", "refs"]
            }
            for n in pairs
        },
        "avg_length": {k: mean(t[k]["length"] for t in public) for k in ARMS},
    }
    return summary, training, public


if __name__ == "__main__":
    assert (
        __debug__
        and len(sys.argv) == 2
        and re.fullmatch("triple[a-z0-9_]+", sys.argv[1])
    )
    out = CR / sys.argv[1]
    out.mkdir(exist_ok=False)
    for f in [__file__, L.__file__]:
        shutil.copy(f, out)
    summary, train, pub = audit()
    dump(out / "summary.json", summary)
    lines(out / "train.jsonl", train)
    lines(out / "public.jsonl", pub)
    dump(
        out / "verified.json",
        {
            "api": 0,
            "grad_steps": 0,
            "confirms": [sha(d / "verified.json") for d in ARMS.values()],
            "files": {p.name: sha(p) for p in out.iterdir()},
        },
    )
    print({k: z for k, z in summary.items() if k not in ["models", "comparisons"]})
