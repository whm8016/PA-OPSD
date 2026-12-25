"""Historical sensitivity only. Compare the deterministic B0 with the original joint01."""

import math
import re
from collections import Counter
from statistics import median

import numpy as np
from safetensors import safe_open

from . import B0, TOUR, card, dump, lines, qid, read, rows, sha
from .review import use
from .supervision import ROOT, TRAIN_PINS, factor_delta, weights


def coverage(out, supervision):
    """Probe the candidate B5 marker pattern on existing B0 texts only."""
    job = TOUR / "b0_fit01"
    sup = read(use(supervision, "summary.json"))["runs"]["b0_fit01"]
    assert sup["receipt"] == sha(job / "returned.json") and sup["n"] == 128
    payload = job / "payload/fit.jsonl"
    log = job / "result/rollouts.jsonl"
    assert sha(log) == read(job / "returned.json")["files"]["result/rollouts.jsonl"]
    assert sha(payload) == sha(B0 / "payload/fit.jsonl")
    totals = Counter()
    detail = []
    for i, (x, s) in enumerate(zip(rows(payload), rows(log), strict=True), 1):
        assert x["id"] == s["id"]
        shown = card(x)["可引用历史"]
        visible = {h.splitlines()[0].strip("[]") for h in shown}
        good = {h.splitlines()[0].strip("[]") for h in shown if h.endswith("正确")}
        old = [q for q in re.findall(r"\[([0-9]{1,8})\]", s["response"]) if q != qid(x)]
        by = {
            "all": old,
            "success": [q for q in old if q in good],
            "visible_other": [q for q in old if q in visible - good],
            "outside": [q for q in old if q not in visible],
        }
        for name, ids in by.items():
            totals[name + "_people"] += int(bool(ids))
            totals[name + "_digits"] += sum(map(len, ids))
        detail.append({"id": x["id"], "ordinal": i, **by})
    assert totals["all_digits"] == sum(
        totals[k + "_digits"] for k in ("success", "visible_other", "outside")
    )
    lines(out / "targets.jsonl", detail)
    summary = {
        "scope": "B5 regex on archived B0 trajectories only, no B5 results",
        "n": len(detail),
        "coverage": totals,
        "api": 0,
        "archive": sha(log),
        "fit": sha(payload),
    }
    dump(out / "summary.json", summary)
    print(summary)


def difference(old, new):
    with safe_open(old, framework="np") as x, safe_open(new, framework="np") as y:
        assert x.keys() == y.keys() and len(x.keys()) == 392

        def mat(src, k):
            return src.get_tensor(k).astype(np.float64)

        distances = []
        for k in x.keys():
            if k.endswith(".lora_A.weight"):
                b = k.replace(".lora_A.", ".lora_B.")
                distances.append(
                    factor_delta(mat(x, k), mat(x, b), mat(y, k), mat(y, b), 2.0)
                )
        assert len(distances) == 196
        return math.sqrt(sum(v * v for v in distances))


def common(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def run(out, pair, supervision):
    comparison = read(use(pair, "summary.json"))
    scored = rows(use(pair, "paired.jsonl"))
    assert comparison["rated"] and set(comparison["groups"]) == {"h0", "b0"}
    assert len(scored) == 280
    sup = read(use(supervision, "summary.json"))["runs"]
    new = TOUR / "b0_fit01"
    checks = [B0, new]
    old, new_records = [rows(p / "result/rollouts.jsonl") for p in checks]
    assert old[:4] == new_records[:4] and len(old) == len(new_records) == 128
    fits = []
    for i, (x, y) in enumerate(zip(old, new_records, strict=True), 1):
        assert all(
            x[k] == y[k]
            for k in ("prompt", "teacher", "id", "keep", "gold", "candidate", "weight")
        )
        fits.append(
            {
                "i": i,
                "id": x["id"],
                "step": (i - 1) // 4 + 1,
                "common": common(x["tokens"], y["tokens"]),
                "sample_equal": x["tokens"] == y["tokens"],
                "ce_equal": x["ce_gradient"] == y["ce_gradient"],
                "kd_equal": x["kl_gradient"] == y["kl_gradient"],
            }
        )
    lines(out / "fit.jsonl", fits)
    model = {}
    for tag, p in zip(("h0", "b0"), checks, strict=True):
        d = read(p / "result/done.json")
        b = read(p / "payload/bind.json")
        receipt = read(p / "returned.json")
        assert receipt["exit"] == 0 and receipt["archive"] == sha(p / "return.tar")
        assert all(sha(p / name) == h for name, h in receipt["files"].items())
        assert all(sha(p / "payload" / name) == h for name, h in b["sha"].items())
        assert (
            d["teacher"] == b["parent"] == TRAIN_PINS[ROOT]
            and d["seed"] == 42
            and d["steps"] == 32
        )
        t = rows(p / "result/steps.jsonl")
        assert len(t) == 32
        assert all(
            g["base_equal"] and g["updated"] and g["grad"] > 0 and g["logit_delta"] > 0
            for g in t
        )
        wd = weights(p / "result/adapter", d["norms"])
        model[tag] = {
            "sha": sha(p / "result/adapter/adapter_model.safetensors"),
            "weight_delta": wd,
            "first_grad": t[0]["grad"],
            "first_logit_delta": t[0]["logit_delta"],
            "ce": sum(len(r["gold"]) for r in rows(p / "result/rollouts.jsonl")),
            "kd": sum(len(r["tokens"]) for r in rows(p / "result/rollouts.jsonl")),
            "gpu_type": d["gpu"],
            "torch": d["torch"],
            "receipt": sha(p / "returned.json"),
        }
    for name in ("fit.jsonl", "dev.jsonl", "gpu.py", "code.zip"):
        assert sha(B0 / "payload" / name) == sha(new / "payload" / name)
    assert sha(B0 / "payload/learn.py") == sha(new / "payload/original.py")
    assert sup["b0_fit01"]["adapter"] == model["b0"]["sha"]
    assert (
        sup["b0_fit01"]["effective_l2"] == model["b0"]["weight_delta"]["effective_l2"]
    )
    assert sup["b0_smoke03"]["first_grad"] == model["b0"]["first_grad"]
    between = difference(
        *(p / "result/adapter/adapter_model.safetensors" for p in checks)
    )
    delta0, delta1 = [model[k]["weight_delta"]["effective_l2"] for k in ("h0", "b0")]
    sim = (delta0**2 + delta1**2 - between**2) / (2 * delta0 * delta1)
    assert -1 <= sim <= 1
    by_group = [[q for q in scored if q["group"] == tag] for tag in ("h0", "b0")]
    a, b = [rows(p / "result/responses.jsonl") for p in checks]
    labels = []
    assert len(a) == len(b) == 140
    for i, (x, y, u, v) in enumerate(zip(a, b, *by_group, strict=True), 1):
        assert x["id"] == y["id"] == u["id"] == v["id"] and x["prompt"] == y["prompt"]
        assert (
            x["prediction"] == y["prediction"]
            and u["q"] == v["q"]
            and u["text_only"] == v["text_only"]
        )
        assert x["content"] == u["content"] and y["content"] == v["content"]
        chars = [k["math"]["main"] for k in (u, v)] if u["text_only"] else None
        labels.append(
            {
                "i": i,
                "id": x["id"],
                "q": u["q"],
                "same": x["content"] == y["content"],
                "common": common(x["tokens"], y["tokens"]),
                "math": chars,
                "outside": [k["old"]["outside"] for k in (u, v)],
                "no_eos": [not k["stopped"] for k in (u, v)],
            }
        )
    lines(out / "deployed.jsonl", labels)
    summary = {
        "training": model,
        "effective_frobenius_between": between,
        "effective_update_cosine": sim,
        "relative_shift_first_grad": (
            model["b0"]["first_grad"] / model["h0"]["first_grad"] - 1
        ),
        "first_changed_train_sample": next(
            t["i"] for t in fits if not t["sample_equal"]
        ),
        "same_online_sample": sum(t["sample_equal"] for t in fits),
        "same_direct_ce": sum(t["ce_equal"] for t in fits),
        "same_direct_kd": sum(t["kd_equal"] for t in fits),
        "median_first_mismatch_train": median(
            t["common"] for t in fits if not t["sample_equal"]
        ),
        "median_first_mismatch_dev": median(
            t["common"] for t in labels if not t["same"]
        ),
        "same_deployed": sum(t["same"] for t in labels),
        "math_transition": Counter("".join(t["math"]) for t in labels if t["math"]),
        "outside_enter": [
            t["i"] for t in labels if not t["outside"][0] and t["outside"][1]
        ],
        "outside_leave": [
            t["i"] for t in labels if t["outside"][0] and not t["outside"][1]
        ],
        "pair": sha(use(pair, "summary.json")),
        "supervision": sha(use(supervision, "summary.json")),
        "scope": "Historical rerun sensitivity only, no official Content or new generation",
        "api": 0,
    }
    assert summary["same_deployed"] == comparison["contrasts"]["b0-h0"]["same_text"]
    dump(out / "summary.json", summary)
    print(summary)
