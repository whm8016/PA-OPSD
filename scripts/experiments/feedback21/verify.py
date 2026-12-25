"""Offline replay of every branch and supervised position. No generation or external scoring."""

import json
import math
from collections import Counter
from pathlib import Path

from . import live


def rows(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def verify_row(tok, row, info, roll, index, method):
    stops = info["stops"]
    assert set(stops) == {151643, 151645}
    draft = info["draft"]
    assert draft[-1] in stops or len(draft) == live.LIMIT
    recovered = live.prepare(tok, row, draft, info["review"], stops, method)
    assert recovered["review_prompt"] == info["review_prompt"]
    recovered["rewrite_seed"] = 731241 + index if recovered["cut"] else None
    suffix = info["suffix"]
    if recovered["cut"]:
        assert suffix[-1] in stops or len(suffix) == live.LIMIT - recovered["cut"]
    tokens = live.finish(tok, recovered, suffix)
    assert recovered == info, (
        index,
        [k for k, v in recovered.items() if info.get(k) != v],
    )
    assert row["id"] == roll["id"] and roll["tokens"] == tokens
    assert (
        roll["prompt"] == live.ids(tok, row["public"])
        and roll["teacher"] == info["teacher"]
    )
    assert roll["response"] == live.plain(tok, tokens)
    assert (roll["teacher"] != info["base_teacher"]) == (info["route"] != "baseline")
    assert 0 < len(tokens) <= live.LIMIT and len(tokens) == len(roll["kl_gradient"])
    cut = info["cut"]
    assert all(v == 0 for v in roll["kl_gradient"][:cut])
    assert all(math.isfinite(v) and v >= 0 for v in roll["kl_gradient"][cut:])
    assert max(roll["kl_gradient"][cut:]) > 0
    if cut:
        assert tokens[:cut] == draft[:cut] and tokens[cut:] == suffix
        assert info["rewrite_prompt"][-cut:] == tokens[:cut]
        assert cut == max(item["end"] for item in info["errors"])
    else:
        assert tokens == draft
    return cut


def verify_feedback(job, tok=None):
    if tok is None:
        from ..tutor_harness20.design import tokenizer

        tok = tokenizer()
    job = Path(job)
    cfg = json.loads((job / "payload/bind.json").read_text("utf8"))
    method = cfg["method"]
    assert method in live.METHODS and cfg["arm"] == "joint"
    n = 4 if cfg["smoke"] else 128
    result = job / "result"
    fit = rows(job / "payload/fit.jsonl")
    fb = rows(result / "feedback.jsonl")
    roll = rows(result / "rollouts.jsonl")
    sup = rows(result / "supervision.jsonl")
    assert len(fit) == 128 and len(fb) == len(roll) == n and len(sup) == n // 4
    assert len({x["id"] for x in fb}) == n
    from ..tutor_loss20 import R

    control = rows(R / "b1_fit01/result/rollouts.jsonl")
    checks = []
    for i, (x, f, a) in enumerate(zip(fit[:n], fb, roll, strict=True)):
        base = control[i]
        assert f["base_teacher"] == base["teacher"] and x["id"] == base["id"]
        assert all(base[k] == a[k] for k in ("prompt", "gold", "keep"))
        assert abs(a["weight"] - 0.5) <= 3e-8
        assert math.isclose(
            a["loss"], a["ce"] + a["weight"] * a["kl"], rel_tol=0, abs_tol=1e-9
        )
        if i < 4:
            assert f["draft"] == base["tokens"]
            assert math.isclose(a["ce"], base["ce"], rel_tol=1e-5)
        cut = verify_row(tok, x, f, a, i, method)
        if cut:
            checks.append((cut, len(a["tokens"]) - cut))
        if i % 4 == 3:
            step = sup[i // 4]
            assert step["method"] == method and step["deterministic"]
            assert (
                step["step"] == step["number"] == i // 4 + 1
                and step["seed"] == 42 + i - 3
            )
            assert (
                step["student_tensors"] == 392
                and step["lr"] == 5e-5
                and step["batch"] == 4
            )
            assert step["ce_norm"] > 0 and step["kd_norm"] > 0
            assert step["teacher_gradients"] == 0 and step["student_change"] > 0
            if i == 3:
                assert len(step["checks"]) == 4 and max(step["checks"]) < 0.012
            observed = sup[i // 4]["suffix_checks"]
            assert [(v["cut"], v["n"]) for v in observed] == checks
            assert all(0 <= v["relative"] < 0.012 for v in observed)
            checks = []
    used = sum(x["route"] == method for x in fb)
    return {
        "method": method,
        "reviewed": n,
        "used": used,
        "baseline": n - used,
        "reasons": dict(Counter(x["reason"] for x in fb)),
        "attempted": sum(x["rewrite_seed"] is not None for x in fb),
        "rewritten": sum(x["cut"] > 0 for x in fb),
        "masked": sum(x["cut"] for x in fb),
        "kl_positions": sum(x["supervised"] for x in fb),
        "draft_tokens": sum(len(x["draft"]) for x in fb),
        "review_tokens": sum(len(x["review"]) for x in fb),
        "suffix_tokens": sum(len(x["suffix"]) for x in fb),
        "rewrites_with_suffix_supervision": sum(
            x["supervised"] for x in fb if x["cut"]
        ),
        "intervention_observed": used > 0,
    }
