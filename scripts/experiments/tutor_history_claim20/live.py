"""Local C live vs B0, from raw training and deployment records only."""

import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import numpy as np
from tokenizers import Tokenizer

from ..tutor_evolve20 import BASE, BUNDLE
from ..tutor_evolve20 import PINS as SOURCE
from ..tutor_feedback20 import R as CR
from ..tutor_feedback20 import core
from ..tutor_readout20 import DEV, PINS, TOK, O, dump, lines, read, rows, sha

B = O / "tutor_loss20_20261220_r1" / "b0_fit01"
C = CR / "live01"


def raw(d, name):
    return rows(d / f"result/{name}.jsonl")


def fingerprint(x):
    return hashlib.sha256(
        json.dumps(
            x, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def ts(x):
    return datetime.fromisoformat(x.rsplit("时间: ", 1)[1].splitlines()[0])


def card(x):
    head, blob = x["public"][1]["content"].split("\n学情记录\n")
    q = head.splitlines()[1].strip("[]")
    status = {}
    for s in json.JSONDecoder().raw_decode(blob)[0]["可引用历史"]:
        k = s.splitlines()[0][1:-1]
        v = s.rsplit("结果: ", 1)[1]
        assert k != q and k.isdigit() and v in ("正确", "错误") and ts(s) < ts(head)
        status.setdefault(k, []).append(v)
    return q, status


def signals(x, t):
    q, status = card(x)
    ms = [m for m in re.finditer(r"\[([0-9]{1,8})\]", t) if m[1] != q]
    keys = [m[1] for m in ms]
    positive = [k for k, v in status.items() if "正确" in v]
    branches = []
    for m in ms:
        state = "A" if m[1] not in status else "C" if m[1] in positive else "B"
        l = re.split(r"[\n。？！!?；;]|\[\d+\]", t[: m.start()])[-1][-26:]
        r = re.split(r"[\n。？！!?；;]|\[\d+\]", t[m.end() : m.end() + 30])[0]
        phrase = l + m[0] + r
        cue = bool(core.CUES.search(phrase))
        praise = bool(core.PRAISE.search(r) and not core.NEG.search(phrase))
        prefix = bool(re.search(r"做对|算对|答对", l) and not core.NEG.search(l))
        active = bool(positive and cue and (state == "A" or (state == "B" and praise)))
        branches.append(
            {
                "old": m[1],
                "state": state,
                "phrase": phrase,
                "cue": cue,
                "praise": praise,
                "prefix": prefix,
                "active": active,
            }
        )
    trigger = bool(ms and branches[0]["active"])
    return {
        "qid": q,
        "status": status,
        "positive": positive,
        "found": keys,
        "branches": branches,
        "first": branches[0]["state"] if ms else "D",
        "trigger": trigger,
        "any_ref": bool(ms),
        "no_ref": not ms,
        "outside": any(z["state"] == "A" for z in branches),
        "within_wrong": any(z["state"] == "B" for z in branches),
        "after_wrong": any(z["state"] == "B" and z["praise"] for z in branches),
        "before_wrong": any(z["state"] == "B" and z["prefix"] for z in branches),
        "success_only": bool(ms) and all(z["state"] == "C" for z in branches),
        "any_trigger": any(z["active"] for z in branches),
        "longer": bool(ms) and len(ms) > 1,
    }


def recheck_root(d):
    p = d / "payload"
    b = read(p / "bind.json")
    ret = read(d / "returned.json")
    assert (
        (d / "verified.json").is_file()
        and ret["exit"] == 0
        and sha(d / "return.tar") == ret["archive"]
    )
    assert all(sha(d / f) == h for f, h in ret["files"].items())
    assert all(sha(p / f) == h for f, h in b["sha"].items())
    assert (
        sha(p / "dev.jsonl") == PINS[DEV]
        and sha(p / "fit.jsonl") == SOURCE[BUNDLE / "fit.jsonl"]
    )
    done = read(d / "result/done.json")
    assert (
        done["seed"] == 42
        and not done["smoke"]
        and done["steps"] == 32
        and done["params"] == 392
    )
    assert b["parent"] == BASE == done["teacher"] and b["method"] == "forward3"
    if d == C:
        assert (
            done["bind"] == sha(p / "bind.json")
            and done["api"] == 0
            and done["verified_base"] == b["revision"]
        )
        assert (
            b["student"] == "sft420"
            and b["arm"] == "live"
            and b["student_sha"] == done["student"] == BASE
            and done["files"] == 9
        )
    else:
        assert b["arm"] == "joint" and b["key"] == "b0"
    assert len(done["norms"]) == 196 and all(
        x["frobenius"] > 0 for x in done["norms"].values()
    )
    diff = math.sqrt(sum(x["frobenius"] ** 2 for x in done["norms"].values()))
    grad = raw(d, "supervision")
    steps = raw(d, "steps")
    assert len(grad) == len(steps) == 32
    for i, (g, s) in enumerate(zip(grad, steps, strict=True), 1):
        assert (
            s["batch"] == i == g["number"] == g["step"]
            and g["batch"] == 4
            and g["lr"] == 5e-5
            and g["seed"] == 42 + 4 * (i - 1)
        )
        assert (
            g["method"] == "forward3"
            and g["deterministic"]
            and g["student_tensors"] == 392
            and g["teacher_gradients"] == 0
        )
        assert (
            s["active_groups"] == 4
            and s["base_equal"]
            and s["updated"]
            and s["logit_delta"] > 0
            and s["grad"] > 0
        )
        assert all(
            g[k] > 0 for k in ("ce_norm", "kd_norm", "joint_norm", "student_change")
        )
    assert len(grad[0]["checks"]) == 4 and max(grad[0]["checks"]) < 0.012
    model = sha(d / "result/adapter/adapter_model.safetensors")
    assert model != BASE
    return {
        "bind": sha(p / "bind.json"),
        "archive": ret["archive"],
        "receipt": sha(d / "verified.json"),
        "weights": model,
        "gpu": done["gpu"],
        "torch": done["torch"],
        "student_delta": diff,
        "gradient_first": max(grad[0]["checks"]),
        "max_ce_grad": max(g["ce_norm"] for g in grad),
        "min_kl_grad": min(g["kd_norm"] for g in grad),
        "min_update": min(g["student_change"] for g in grad),
        "steps": len(steps),
        "lora": 196,
    }


def change(pairs, k):
    z = [int(x["live"][k]) - int(x["b0"][k]) for x in pairs]
    keys = sorted({x["qid"] for x in pairs})
    idx = np.array([keys.index(x["qid"]) for x in pairs])
    num = np.bincount(idx, weights=z)
    den = np.bincount(idx)
    draw = np.random.default_rng(42).integers(0, len(keys), (10000, len(keys)))
    dist = num[draw].sum(axis=1) / den[draw].sum(axis=1)
    return {
        "b0": sum(t["b0"][k] for t in pairs),
        "live": sum(t["live"][k] for t in pairs),
        "gained": z.count(1),
        "lost": z.count(-1),
        "same": z.count(0),
        "difference": mean(z),
        "ci": np.quantile(dist, [0.025, 0.975]).tolist(),
    }


def audit():
    base = recheck_root(B)
    live = recheck_root(C)
    assert (
        base["torch"] == live["torch"]
        and base["gpu"] == live["gpu"]
        and base["weights"] != live["weights"]
    )
    for f in ("fit.jsonl", "dev.jsonl", "original.py", "code.zip", "learn.py"):
        assert sha(B / "payload" / f) == sha(
            C / "payload" / ("b0.py" if f == "learn.py" else f)
        )
    assert (
        sha(Path(core.__file__)) == sha(C / "payload/core.py") and sha(TOK) == PINS[TOK]
    )
    tok = Tokenizer.from_file(str(TOK))

    def enc(z):
        return tok.encode(z, add_special_tokens=False).ids

    def encode(v):
        assert [z["role"] for z in v] == ["system", "user"]
        return enc(
            "".join(f"<|im_start|>{z['role']}\n{z['content']}<|im_end|>\n" for z in v)
            + "<|im_start|>assistant\n"
        )

    def demonstrate(x, u, v):
        text = x["content"]
        c = signals(x, text)
        goal = x["teacher"][1]["content"].splitlines()[-1]
        ids = re.findall(r"\[([0-9]{1,8})\]", goal)
        assert sorted(ids) == sorted(c["positive"])
        assert ("没有可核实的异题成功记录" in goal) == (not ids)
        assert ("不能推测学生用过哪种解法" in goal) == bool(ids)
        spans = []
        mapped = tok.encode(text, add_special_tokens=False)
        for m in re.finditer(r"\[([0-9]{1,8})\]", text):
            if m[1] == c["qid"] or m[1] in c["status"]:
                continue
            slots = [
                j
                for j, (l, r) in enumerate(mapped.offsets)
                if r > m.start(1) and l < m.end(1)
            ]
            assert slots and [mapped.ids[j] for j in slots] == enc(m[1])
            assert all(u["keep"][j] == v["keep"][j] == 1 for j in slots)
            spans.append(
                {
                    "old": m[1],
                    "slots": slots,
                    "before": tok.decode(
                        v["gold"][: slots[0]], skip_special_tokens=False
                    )[-34:],
                    "b0_ce": [u["ce_gradient"][j] for j in slots],
                    "live_ce": [v["ce_gradient"][j] for j in slots],
                    "same_live_prefix": v["gold"][: slots[0]]
                    == v["tokens"][: slots[0]],
                }
            )
        assert bool(spans) == c["outside"]
        return {
            "first": c["first"],
            "found": c["found"],
            "trigger": c["trigger"],
            "outside": spans,
            "orig_allowed": ids,
        }

    fit = rows(C / "payload/fit.jsonl")
    dev = rows(C / "payload/dev.jsonl")
    assert (
        len({z["id"] for z in fit}) == len(fit) == 128
        and len({z["id"] for z in dev}) == len(dev) == 140
    )
    assert {z["id"].split("||")[0] for z in fit}.isdisjoint(
        {z["id"].split("||")[0] for z in dev}
    )
    (snapshot,) = raw(C, "snapshot")
    assert snapshot["teacher"] == snapshot["student"] == BASE and snapshot[
        "rows"
    ] == fingerprint(fit)
    assert (
        snapshot["reload"]
        and snapshot["seed"] == 42
        and snapshot["deterministic"]
        and snapshot["steps"] == 32
    )
    assert math.isclose(snapshot["student_l2"], live["student_delta"])
    guards = raw(C, "guards")
    assert len(guards) == 32
    for i, g in enumerate(guards):
        assert (
            g["offset"] == 4 * i
            and g["mode_and_params_equal"]
            and g["rng_before"] == g["rng_after"]
        )
        assert (
            not g["self_critic"]
            and g["current_adapter"] == "default"
            and g["requires_grad"] == 392
        )
    train = []
    pairs = []
    for i, (x, u, v, r) in enumerate(
        zip(
            fit, raw(B, "rollouts"), raw(C, "rollouts"), raw(C, "feedback"), strict=True
        )
    ):
        assert x["id"] == u["id"] == v["id"] == r["id"]
        assert u["prompt"] == v["prompt"] == encode(x["public"])
        assert u["gold"] == v["gold"] == enc(x["content"]) + [151645]
        assert u["keep"] == v["keep"] == [1] * len(u["gold"])
        assert u["weight"] == v["weight"] and math.isclose(
            v["weight"], 0.5, abs_tol=3e-8, rel_tol=0
        )
        for a in (u, v):
            assert (
                a["response"] == tok.decode(a["tokens"], skip_special_tokens=False)
                and 0 < len(a["tokens"]) <= 192
            )
            assert math.isclose(
                a["loss"], a["ce"] + a["kl"] * a["weight"], abs_tol=1e-10, rel_tol=0
            )
            for field, ref in (("kl_gradient", "tokens"), ("ce_gradient", "gold")):
                assert (
                    len(a[field]) == len(a[ref])
                    and max(a[field]) > 0
                    and all(math.isfinite(k) and k >= 0 for k in a[field])
                )
        s = signals(x, v["response"])
        ce_case = demonstrate(x, u, v)
        old = signals(x, u["response"])
        for k in ("status", "qid", "found", "positive"):
            assert s[k] == r["claim"][k]
        assert s["trigger"] == r["claim"]["eligible"] == (r["route"] == "notice")
        assert s["first"] == r["claim"]["truth"] and r["self_review"] is None
        assert (
            fingerprint(v["prompt"]) == r["prefix_sha"]
            and fingerprint(v["tokens"]) == r["tokens_sha"]
        )
        assert (
            u["teacher"] == encode(x["teacher"])
            and fingerprint(u["teacher"]) == r["original_teacher_sha"]
        )
        branch = None
        value = None
        if s["trigger"]:
            choices = "、".join("[" + k + "]" for k in s["positive"])
            msg = (
                "\n旧题核对。若要回顾学生答对的题，只可引用"
                + choices
                + "。没有合适的例子就直接讲本题。不把错题称为成功经验，不猜学生的解法，不提核对过程。"
            )
            assert v["teacher"] == encode(
                [
                    x["teacher"][0],
                    dict(x["teacher"][1], content=x["teacher"][1]["content"] + msg),
                ]
            )
            slot = r["slot"]
            assert slot is not None
            pos = slot["pos"]
            actual = enc(s["found"][0] + "]")
            before = tok.decode(v["tokens"][:pos], skip_special_tokens=False)
            assert v["response"].startswith(
                before + s["found"][0] + "]"
            ) and before.endswith("[")
            assert actual == slot["actual"] == v["tokens"][pos : pos + len(actual)]
            branches = [enc(k + "]") for k in s["positive"]]
            stop = next(
                j
                for j in range(1, len(actual) + 1)
                if not any(b[:j] == actual[:j] for b in branches)
            )
            branch = pos + stop - 1
            assert (
                branch == slot["branch"]
                and slot["sample"] == v["tokens"][branch]
                and slot["sample"] not in slot["good"]
            )
            assert fingerprint(v["tokens"][:branch]) == slot["prefix_sha"]
            value = v["kl_gradient"][branch]
        else:
            assert u["teacher"] == v["teacher"]
        assert fingerprint(v["teacher"]) == r["teacher_sha"]
        if i < 4:
            assert all(
                u[k] == v[k]
                for k in ("tokens", "ce", "ce_gradient", "gold", "prompt", "candidate")
            )
            assert (u["kl_gradient"] != v["kl_gradient"]) == s["trigger"]
        train.append(
            {
                "i": i,
                "id": x["id"],
                "qid": s["qid"],
                "first": s["first"],
                "actual_trigger": s["trigger"],
                "b0_trigger": old["trigger"],
                "all_refs": s["branches"],
                "positive": s["positive"],
                "more": s["any_trigger"],
                "branch": branch,
                "branch_kl": value,
                "b0_branch_kl": u["kl_gradient"][branch]
                if i < 4 and branch is not None
                else None,
                "same_rollout": u["tokens"] == v["tokens"],
                "gold_problem": ce_case["trigger"],
                "demonstration": ce_case,
                "first_ce_equal": u["ce_gradient"] == v["ce_gradient"],
                "weight": v["weight"],
            }
        )
    for i, (x, u, v) in enumerate(
        zip(dev, raw(B, "responses"), raw(C, "responses"), strict=True)
    ):
        assert (
            x["id"] == u["id"] == v["id"]
            and x["prediction"] == u["prediction"] == v["prediction"]
        )
        assert encode(x["public"]) == u["prompt"] == v["prompt"]
        assert "旧题核对。" not in x["public"][1]["content"]
        p = {}
        for arm, y in (("b0", u), ("live", v)):
            toks = y["tokens"]
            assert len(toks) <= 192 and y["content"] == tok.decode(
                toks, skip_special_tokens=True
            )
            assert not set(toks[:-1]) & {151645, 151643}
            p[arm] = dict(
                **signals(x, y["content"]),
                content=y["content"],
                empty=not y["content"].strip(),
                length=len(toks),
                capped=len(toks) == 192 and toks[-1] not in {151645, 151643},
            )
        pairs.append(
            dict(
                i=i,
                id=x["id"],
                qid=p["live"]["qid"],
                both_prompt=fingerprint(u["prompt"]),
                same_output=u["content"] == v["content"],
                same_tokens=u["tokens"] == v["tokens"],
                same_first8=u["tokens"][:8] == v["tokens"][:8],
                same_ref=p["b0"]["found"] == p["live"]["found"],
                **p,
            )
        )
    active = [x for x in train if x["actual_trigger"]]
    spans = [t for z in train for t in z["demonstration"]["outside"]]
    summary = {
        "baseline": base,
        "live": live,
        "fit": 128,
        "dev": 140,
        "checked_prompts": 140,
        "fit_questions": len({t["qid"] for t in train}),
        "dev_questions": len({t["qid"] for t in pairs}),
        "matched": len(active),
        "steps_touched": len({t["i"] // 4 for t in active}),
        "mixed_weight": sum(x["weight"] != 0.5 for x in train),
        "route": dict(Counter(z["first"] for z in active)),
        "first": dict(Counter(z["first"] for z in train)),
        "nonzero": sum(z["branch_kl"] > 0 for z in active),
        "early": sum(z["branch"] < 8 for z in active),
        "unseen_later": sum(z["more"] and not z["actual_trigger"] for z in train),
        "not_in_baseline": sum(not z["b0_trigger"] for z in active),
        "overlap": sum(z["b0_trigger"] for z in active),
        "baseline_would_trigger": sum(z["b0_trigger"] for z in train),
        "equal_rollout": sum(z["same_rollout"] for z in train),
        "ce_target_would_trigger": sum(z["gold_problem"] for z in train),
        "both_ce_feedback": sum(z["gold_problem"] for z in active),
        "ce_readout": {
            "orig_whitelist": sum(
                bool(z["demonstration"]["orig_allowed"]) for z in train
            ),
            "reordered": sum(
                z["demonstration"]["orig_allowed"] != z["positive"] for z in active
            ),
            "first": dict(Counter(z["demonstration"]["first"] for z in train)),
            "any_outside": sum(bool(z["demonstration"]["outside"]) for z in train),
            "outside_spans": len(spans),
            "outside_digits": sum(len(t["slots"]) for t in spans),
            "b0_nonzero_digits": sum(g > 0 for t in spans for g in t["b0_ce"]),
            "live_nonzero_digits": sum(g > 0 for t in spans for g in t["live_ce"]),
            "same_live_prefix": sum(t["same_live_prefix"] for t in spans),
            "active_outside": sum(bool(z["demonstration"]["outside"]) for z in active),
            "same_first_outside": [
                z["i"]
                for z in active
                if z["demonstration"]["first"] == "A"
                and z["demonstration"]["found"][0] == z["all_refs"][0]["old"]
            ],
        },
        "first_batch": [
            {
                k: t[k]
                for k in (
                    "i",
                    "actual_trigger",
                    "branch",
                    "branch_kl",
                    "b0_branch_kl",
                    "first_ce_equal",
                    "same_rollout",
                )
            }
            for t in train[:4]
        ],
        "identical": {
            k: sum(z[k] for z in pairs)
            for k in ("same_output", "same_tokens", "same_first8", "same_ref")
        },
        "mean_length": {k: mean(z[k]["length"] for z in pairs) for k in ("b0", "live")},
        "changes": {
            k: change(pairs, k)
            for k in (
                "any_ref",
                "no_ref",
                "outside",
                "within_wrong",
                "after_wrong",
                "before_wrong",
                "success_only",
                "trigger",
                "any_trigger",
                "longer",
                "empty",
                "capped",
            )
        },
    }
    return summary, train, pairs


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) == 2 and re.fullmatch("[a-z0-9_]+", sys.argv[1])
    out = CR / sys.argv[1]
    out.mkdir(exist_ok=False)
    shutil.copyfile(__file__, out / "live.py")
    result, train, pairs = audit()
    dump(out / "summary.json", result)
    lines(out / "train.jsonl", train)
    lines(out / "public.jsonl", pairs)
    dump(
        out / "verified.json",
        {
            "steps": 0,
            "new_api": 0,
            "training_replayed": 128,
            "development": 140,
            "controls": [sha(b / "verified.json") for b in [B, C]],
            "files": {p.name: sha(p) for p in out.iterdir()},
        },
    )
    print(
        {
            k: z
            for k, z in result.items()
            if k not in {"baseline", "live", "first_batch", "changes"}
        }
    )
    print(
        {
            k: (z["b0"], z["live"], z["gained"], z["lost"])
            for k, z in result["changes"].items()
        }
    )
