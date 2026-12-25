"""CPU verification of archived training artifacts. No remote access or model calls."""

import math
import re
from collections import Counter

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

from ..dk_teacher128 import MATCH, PANEL
from ..dk_teacher128.evidence import evidence, raw
from . import (
    B0,
    DEV,
    EOS,
    GEN,
    PINS,
    TOK,
    TOUR,
    O,
    card,
    dump,
    header,
    lines,
    qid,
    read,
    rows,
    sha,
)
from .audit import bind_hash, prompt, verify

SFT = O / "matched420_bupt_20261215_r1/sft420/adapter"
FIT = B0 / "payload/fit.jsonl"
ROOT = SFT / "adapter_model.safetensors"
TRAIN_PINS = {
    ROOT: "8dee48a365b1e490e8b1df8cef340b9efdb66c2b8e66c793d671afcb41046008",
    SFT
    / "adapter_config.json": "3a2ecd27bc4f58d4a9e71a4aaaae5e3542f91310bac7f773ac99136c5e9764f6",
    FIT: "ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
    MATCH
    / "sft420.jsonl": "8e4abd5ffa92d43ebf096c43294dc808ecb62a452824e94dce02a2557800dbca",
    PANEL: "6b9a8ee41a4de3d38c22afc970d298b7d1864a1c2053e341bdbca14d51c4ae26",
    raw
    / "sft_legacy.jsonl": "153e86df76d96731db8ec34e0c5c2b06fc2b8d82ae40bb5ec2c1e098e1a79e89",
    B0
    / "payload/code.zip": "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
    B0
    / "payload/gpu.py": "ff7129a96255012232203c471908ecb1569544684171661fa21df58c33737528",
    B0
    / "payload/learn.py": "1d0bd6e3d1503f10642f2431e05ea87a0b1f11e40fd73b06605d39486f643377",
}
EXPECTED = {
    "b0": "forward3",
    "b1": "forward",
    "b2": "reverse",
    "b3": "jsd",
    "b4": "jsd4",
    "b5": "evidence",
}

B5_PINS = {
    "learn.py": "1fa4cfef8fd4ddaff2940621abd7e4e3b28d1a82a4fa4be431c6850d13a83fe9",
    "signals.py": "c4bdb8922f227a6e2ddede657eb37bb086e9c130a886ccd473ee21db4b9a2886",
}


def evidence_targets(x, row, decision, enc):
    """Check B5 using only generated token strings, never re-tokenizing the answer."""
    assert x["id"] == decision["id"] == row["id"] and decision["method"] == "evidence"
    ids = row["tokens"]
    assert decision["tokens"] == ids and decision["qid"] == qid(x)
    text = enc.decode(ids, skip_special_tokens=False)
    assert text == row["response"]
    visible = {h.splitlines()[0].strip("[]") for h in card(x)["可引用历史"]}
    found, marked, outside = [], [], []
    for m in re.finditer(r"\[([0-9]{1,8})\]", text):
        q = m[1]
        if q == qid(x):
            continue
        found.append(q)
        a = m.start(1)
        for k, digit in enumerate(q):
            pos = [
                i
                for i, token in enumerate(ids)
                if enc.decode([token]) == digit
                and enc.decode(ids[:i], skip_special_tokens=False) == text[: a + k]
            ]
            assert len(pos) == 1
            marked.append(pos[0])
            if q not in visible:
                outside.append(pos[0])
    assert decision["marks"]["cited"] == found
    assert decision["marks"]["evidence"] == decision["marked"] == marked
    assert decision["weight_sum"] == len(ids) + 2 * len(marked)
    assert 0 <= decision["rel"] < 0.012
    return {"marked": marked, "outside": outside, "error": decision["rel"]}


def factor_delta(a0, b0, a, b, scaling):
    # BA - B0 A0 = (B-B0)A + B0(A-A0). Trace in the small rank space.
    left = np.concatenate((b - b0, b0), axis=1)
    right = np.concatenate((a, a - a0), axis=0)
    norm2 = np.sum((left.T @ left) * (right @ right.T))
    return abs(scaling) * math.sqrt(norm2)


def weights(folder, stats):
    cfg = read(folder / "adapter_config.json")
    assert (
        cfg["lora_alpha"] == 16
        and cfg["r"] == 8
        and not cfg["use_dora"]
        and not cfg["use_rslora"]
    )
    assert not cfg["rank_pattern"] and not cfg["alpha_pattern"]
    assert set(cfg["target_modules"]) == {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
    with (
        safe_open(ROOT, framework="np") as old,
        safe_open(folder / "adapter_model.safetensors", framework="np") as new,
    ):
        names = old.keys()
        assert len(new.keys()) == 392 and set(new.keys()) == set(names)
        prefixes = {
            n.removesuffix(".lora_A.weight")
            for n in names
            if n.endswith(".lora_A.weight")
        }
        assert len(prefixes) == 196 and prefixes == set(stats)
        deltas = {}
        changed = []
        for name in sorted(prefixes):
            mats = []
            for z in (old, new):
                t = [z.get_tensor(name + ".lora_" + k + ".weight") for k in ("A", "B")]
                assert all(v.dtype == np.float32 and np.isfinite(v).all() for v in t)
                assert t[0].shape[0] == t[1].shape[1] == 8
                mats.append([v.astype(np.float64) for v in t])
            (a0, b0), (a, b) = mats
            changed.extend([float(np.sum((a - a0) ** 2)), float(np.sum((b - b0) ** 2))])
            d = factor_delta(a0, b0, a, b, 2)
            deltas[name] = d
            assert d > 0 and math.isclose(
                d, stats[name]["frobenius"], rel_tol=1e-6, abs_tol=1e-11
            ), name
    return {
        "effective_l2": math.sqrt(sum(v * v for v in deltas.values())),
        "min_effective": min(deltas.values()),
        "layers": len(deltas),
        "raw_change_l2": math.sqrt(sum(changed)),
        "changed_tensors": sum(x > 0 for x in changed),
    }


def panel():
    for f, h in {**PINS, **TRAIN_PINS}.items():
        assert sha(f) == h, f
    f, d, whole = rows(FIT), rows(DEV), rows(MATCH / "sft420.jsonl")
    assert len(f) == 128 and len(d) == 140 and len(whole) == 420
    assert [x["id"] for x in f] == read(PANEL)["fit"]
    assert len({x["id"] for x in f}) == 128 and len({x["id"] for x in whole}) == 420
    originals = {x["id"]: x for x in whole}
    first = {
        x["sample_id"]: x["messages"][1]["content"]
        for x in rows(raw / "sft_legacy.jsonl")
    }
    assert all(x["content"] == originals[x["id"]]["content"] for x in f)
    assert set(first) == set(originals)
    qid_overlap = sorted(set(map(qid, whole)) & set(map(qid, d)))

    def stem(x):
        h = header(x).split("\n知识点:")[0].splitlines()[2:]
        return re.sub(r"\s", "", "".join(h))

    stem_overlap = sorted(set(map(stem, whole)) & set(map(stem, d)))

    def uid(x):
        return x["id"].split("|", 1)[0]

    uid_overlap = sorted(set(map(uid, whole)) & set(map(uid, d)))
    assert not qid_overlap and not uid_overlap
    evs = []
    for x in f:
        user = x["public"][1]["content"]
        guide = x["teacher"][1]["content"]
        assert x["teacher"][0] == x["public"][0] and guide.startswith(
            user + "\n教师备课"
        )
        assert "教师备课" not in user and x["prediction"] in user
        v = evidence(x, first[x["id"]])
        assert len(v["prior"]) + v["same"] == 199 and v["later"] == 0
        assert all(
            h in v["prior"] and not h.startswith("[" + qid(x) + "]")
            for h in v["visible"]
        )
        evs.append(v)
    return (
        f,
        d,
        {
            "full_train": len(whole),
            "subset": len(f),
            "fit_questions": len(set(map(qid, f))),
            "dev": len(d),
            "dev_questions": len(set(map(qid, d))),
            "user_overlap": len(uid_overlap),
            "qid_overlap": len(qid_overlap),
            "normalized_stem_overlap": len(stem_overlap),
            "train_visible_events": sum(len(v["visible"]) for v in evs),
            "train_same_time_people": sum(v["same"] > 0 for v in evs),
            "train_later_people": sum(v["later"] > 0 for v in evs),
        },
    )


def trajectory(i, x, r, enc):
    p = prompt(enc, x["public"])
    teacher = prompt(enc, x["teacher"])
    gold = enc.encode(x["content"], add_special_tokens=False).ids + [151645]
    assert (
        r["prompt"] == p
        and r["teacher"] == teacher
        and r["gold"] == gold
        and r["id"] == x["id"]
    )
    cew = len(gold)
    assert r["keep"] == [1] * cew and len(r["ce_gradient"]) == cew
    y = r["tokens"]
    assert (
        0 < len(y) <= 192 and len(y) == len(r["kl_gradient"]) and not set(y[:-1]) & EOS
    )
    assert y[-1] in EOS or len(y) == 192
    assert max(len(p) + cew, len(p) + len(y), len(teacher) + len(y)) <= 32768
    assert r["response"] == enc.decode(y, skip_special_tokens=False)
    assert all(math.isfinite(v) and v >= 0 for v in r["ce_gradient"] + r["kl_gradient"])
    assert max(r["ce_gradient"]) > 0 and max(r["kl_gradient"]) > 0
    assert abs(r["weight"] - 0.5) <= 3e-8
    assert abs(r["loss"] - r["ce"] - r["weight"] * r["kl"]) < 1e-10
    return {
        "i": i,
        "id": x["id"],
        "q": qid(x),
        "public_len": len(p),
        "teacher_len": len(teacher),
        "public_prefix": bind_hash(p),
        "teacher_prefix": bind_hash(teacher),
        "gold": bind_hash(gold),
        "gold_n": cew,
        "sampled": bind_hash(y),
        "sampled_n": len(y),
        "sampled_stop": y[-1] in EOS,
        "student_first_offset": len(p) - 1,
        "teacher_first_offset": len(teacher) - 1,
        "kd_weight": r["weight"],
        "ce_positive": sum(v > 0 for v in r["ce_gradient"]),
        "kd_positive": sum(v > 0 for v in r["kl_gradient"]),
        "first8_share": sum(r["kl_gradient"][:8]) / sum(r["kl_gradient"]),
    }


def run(out, *tags):
    assert tags and len(tags) == len(set(tags))
    enc = Tokenizer.from_file(str(TOK))
    train, dev, protocol = panel()
    plan = read(TOUR / "plan.json")
    assert plan["fit_ids"] == [r["id"] for r in train] and plan["dev_ids"] == [
        x["id"] for x in dev
    ]
    audit = {
        "api": 0,
        "steps_run_here": 0,
        "panel": protocol,
        "runs": {},
        "gen": read(GEN),
        "pins": {str(k): v for k, v in {**PINS, **TRAIN_PINS}.items()},
        "plan": sha(TOUR / "plan.json"),
    }
    assert set(audit["gen"]["eos_token_id"]) == EOS
    initial = None
    exact = []
    batches = {}
    for tag in tags:
        z = re.fullmatch(r"(b[0-5])_(smoke|fit)\d+", tag)
        assert z
        arm, kind = z.groups()
        smoke = kind == "smoke"
        job = TOUR / tag
        package = job / "payload"
        tgt = job / "result"
        receipt = read(job / "returned.json")
        assert receipt["exit"] == 0 and receipt["archive"] == sha(job / "return.tar")
        assert all(sha(job / name) == h for name, h in receipt["files"].items())
        binding = read(package / "bind.json")
        assert (
            binding["key"] == arm
            and binding["method"] == EXPECTED[arm]
            and binding["smoke"] == smoke
        )
        if arm == "b4":
            assert binding["supplement"] == sha(TOUR / "预案.md")
        if arm == "b5":
            assert binding["supplement"] == sha(TOUR / "补充预案.md")
            assert all(binding["sha"][name] == h for name, h in B5_PINS.items())
        assert (
            binding["parent"] == TRAIN_PINS[ROOT] and binding["plan"] == audit["plan"]
        )
        for name, h in binding["sha"].items():
            assert sha(package / name) == h
        for preserved in ("code.zip", "gpu.py", "fit.jsonl", "dev.jsonl", "learn.py"):
            local = "original.py" if preserved == "learn.py" else preserved
            assert sha(package / local) == sha(B0 / "payload" / preserved)
        cfg = read(tgt / "done.json")
        assert (
            cfg["teacher"] == TRAIN_PINS[ROOT]
            and cfg["params"] == 392
            and cfg["seed"] == 42
        )
        assert cfg["smoke"] == smoke and cfg["arm"] == "joint"
        r = rows(tgt / "rollouts.jsonl")
        steps = rows(tgt / "steps.jsonl")
        sg = rows(tgt / "supervision.jsonl")
        n = 4 if smoke else 128
        assert len(r) == n and len(steps) == len(sg) == cfg["steps"] == n // 4
        if initial is None:
            initial = r[:4]
        for a, b in zip(initial, r[:4], strict=True):
            assert all(
                a[k] == b[k]
                for k in (
                    "teacher",
                    "prompt",
                    "gold",
                    "keep",
                    "tokens",
                    "ce",
                    "ce_gradient",
                    "weight",
                )
            )
        traj = [
            trajectory(i, x, y, enc)
            for i, (x, y) in enumerate(zip(train[:n], r, strict=True), 1)
        ]
        extra = {}
        if arm == "b5":
            signals = [
                evidence_targets(x, y, d, enc)
                for x, y, d in zip(
                    train[:n], r, rows(tgt / "decision.jsonl"), strict=True
                )
            ]
            for t, signal in zip(traj, signals, strict=True):
                t["evidence"] = signal
            extra["weighted_users"] = sum(bool(s["marked"]) for s in signals)
            extra["weighted_tokens"] = sum(len(s["marked"]) for s in signals)
            extra["weighted_outside_users"] = sum(bool(s["outside"]) for s in signals)
            extra["weighted_outside_tokens"] = sum(len(s["outside"]) for s in signals)
            extra["max_error_all"] = max(s["error"] for s in signals)
            assert extra["weighted_tokens"] > 0
        lines(out / (tag + ".jsonl"), traj)
        trace = []
        for j, (s, v) in enumerate(zip(steps, sg, strict=True), 1):
            assert v["number"] == v["step"] == s["batch"] == j and v[
                "seed"
            ] == 42 + 4 * (j - 1)
            assert v["lr"] == 5e-5 and v["batch"] == s["active_groups"] == 4
            assert (
                v["teacher_gradients"] == 0
                and v["student_tensors"] == 392
                and v["student_change"] > 0
            )
            assert (
                s["base_equal"]
                and s["updated"]
                and s["logit_delta"] > 0
                and s["grad"] > 0
            )
            assert s["tokens"] == sum(len(y["tokens"]) for y in r[4 * j - 4 : 4 * j])
            assert s["direct_grad"] == r[4 * j - 4]["kl_gradient"]
            assert (
                v["method"] == EXPECTED[arm] and v["ce_norm"] > 0 and v["kd_norm"] > 0
            )
            sq = (
                v["ce_norm"] ** 2
                + v["kd_norm"] ** 2
                + 2 * v["cosine"] * v["ce_norm"] * v["kd_norm"]
            )
            assert math.isclose(s["grad"], math.sqrt(sq), rel_tol=1e-4)
            trace.append(abs(s["grad"] - math.sqrt(sq)) / s["grad"])
        assert len(sg[0]["checks"]) == 4 and max(sg[0]["checks"]) < 0.012
        effective = weights(tgt / "adapter", cfg["norms"])
        if smoke:
            assert math.isclose(
                effective["raw_change_l2"], sg[0]["student_change"], rel_tol=1e-5
            )
        output = rows(tgt / "responses.jsonl")
        for a, x in zip(output, dev[: 4 if smoke else 140], strict=True):
            verify(a, x, enc)
        det = all(v.get("deterministic", False) for v in sg)
        if det:
            exact.append(sg[0]["ce_norm"])
            if arm != "b5":
                assert (
                    binding["sha"]["learn.py"]
                    == "5362fb95d4ddbd0c6d1ac4636f9d5b5e0e823d74d3e55e8f320b85589349db1c"
                )
            if arm in batches:
                assert batches[arm] == (r[:4], sg[0], steps[0])
            batches[arm] = (r[:4], sg[0], steps[0])
        assert det or smoke
        audit["runs"][tag] = dict(
            method=EXPECTED[arm],
            deterministic=det,
            receipt=sha(job / "returned.json"),
            supervision=sha(tgt / "supervision.jsonl"),
            adapter=sha(tgt / "adapter/adapter_model.safetensors"),
            **effective,
            n=n,
            dev=len(output),
            updates=len(steps),
            max_direct_error=max(sg[0]["checks"]),
            max_joint_error=max(trace),
            first_ce=sg[0]["ce_norm"],
            first_kd=sg[0]["kd_norm"],
            first_cosine=sg[0]["cosine"],
            first_grad=steps[0]["grad"],
            clipped=sum(s["grad"] > 1 for s in steps),
            total_ce=sum(len(a["gold"]) for a in r),
            total_kd=sum(len(a["tokens"]) for a in r),
            fraction_first8=np.mean([x["first8_share"] for x in traj]).item(),
            kd_weight_counts=Counter(str(x["weight"]) for x in r),
            **extra,
        )
    assert len(set(exact)) <= 1, "deterministic CE or training code differs"
    audit["common_first_trajectory"] = True
    audit["deterministic_ce_matches"] = len(exact)
    audit["direct_checks"] = {}
    for old, new in (("b0", "b1"), ("b3", "b4"), ("b0", "b5"), ("b1", "b5")):
        if old not in batches or new not in batches:
            continue
        before, after = batches[old], batches[new]
        err = []
        for i, (l, r) in enumerate(zip(before[0], after[0], strict=True)):
            n = len(l["tokens"])
            assert l["tokens"] == r["tokens"]
            w = np.ones(n)
            w[:8] = 3
            ratio = w.sum() / n / w if old == "b0" else 4.0
            if new == "b5":
                weights_old = w if old == "b0" else np.ones(n)
                weights_new = np.ones(n)
                weights_new[signals[i]["marked"]] = 3
                ratio = (weights_new / weights_new.sum()) / (
                    weights_old / weights_old.sum()
                )
            pred = np.asarray(l["kl_gradient"]) * ratio
            true = np.asarray(r["kl_gradient"])
            err.append(float(np.linalg.norm(pred - true) / np.linalg.norm(true)))
            if old == "b3":
                assert r["kl"] == l["kl"] * 4
        assert max(err) < 0.012, (old, new, err)
        audit["direct_checks"][new + "-vs-" + old] = {
            "n": 4,
            "relative_l2_by_row": err,
            "parameter_kd_ratio": after[1]["kd_norm"] / before[1]["kd_norm"],
        }
    dump(out / "summary.json", audit)
    print(protocol)
    print(
        [
            (tag, x["changed_tensors"], x["first_ce"], x["first_kd"], x["effective_l2"])
            for tag, x in audit["runs"].items()
        ]
    )
