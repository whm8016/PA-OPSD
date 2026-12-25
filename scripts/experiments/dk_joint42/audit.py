"""Independent CPU check of saved LoRA changes, paired means and student/teacher provenance."""

import math
import statistics
import sys
from collections import defaultdict

import numpy as np
from safetensors.numpy import load_file

from . import (
    ARMS,
    SRC,
    START,
    TEACHER,
    G,
    O,
    R,
    dump,
    header,
    load,
    qid,
    read,
    rows,
    sha,
)
from .analysis import ALL, KEYS
from .checks import repeat, verify


def weight_check():
    sft = O / "matched420_bupt_20261215_r1/sft420/adapter/adapter_model.safetensors"
    start = G / "uniform/adapter/adapter_model.safetensors"
    assert sha(sft) == TEACHER and sha(start) == START
    old = load_file(str(start))
    pair = read(R / "formal_pair.json")
    states = {}
    audit = {}
    for arm in ARMS:
        job = R / pair["tags"][arm]
        info = verify(job, arm, False)
        opts = read(job / "result/done.json")
        filename = job / "result/adapter/adapter_model.safetensors"
        state = load_file(str(filename))
        assert state.keys() == old.keys() and len(state) == 392
        states[arm] = state
        norms = {}
        count = 0
        for name, x in state.items():
            assert x.shape == old[name].shape and np.isfinite(x).all()
            diff = int(np.count_nonzero(x != old[name]))
            assert diff
            count += diff
            if not name.endswith(".lora_A.weight"):
                continue
            b = name.replace(".lora_A.", ".lora_B.")
            left = np.concatenate([state[b], -old[b]], axis=1).astype(np.float64)
            right = np.concatenate([x, old[name]], axis=0).astype(np.float64)
            norm = 2 * math.sqrt(np.sum((left.T @ left) * (right @ right.T)))
            key = name.removesuffix(".lora_A.weight")
            assert math.isclose(
                norm, opts["norms"][key]["frobenius"], rel_tol=1e-7, abs_tol=1e-8
            )
            norms[key] = norm
        change = math.sqrt(sum(z * z for z in norms.values()))
        assert len(norms) == 196 and math.isclose(change, info["l2"], rel_tol=1e-7)
        train = rows(job / "result/rollouts.jsonl")
        steps = rows(job / "result/steps.jsonl")
        assert len(train) == 128 and len(steps) == 32
        dummy = read(job / "first_replay.json")
        assert dummy["step_bitwise_equal"] and dummy["first_batch_exact"]
        stats = dict(
            changed_coefficients=count,
            number=sum(x.size for x in state.values()),
            modules=len(norms),
            saved_effective_delta=change,
            min_update=min(norms.values()),
            max_update=max(norms.values()),
            sha=sha(filename),
            step1=read(job / "result/step1.json"),
            peak_GiB=opts["peak"] / 2**30,
            input_max=max(len(x["prompt"]) for x in train),
            kl_context_max=max(len(x["teacher"]) + len(x["tokens"]) for x in train),
            ce_context_max=max(len(x["prompt"]) + len(x["gold"]) for x in train),
            avg_loss_ce_scaled=statistics.mean(x["ce"] for x in train),
            avg_loss_kl_scaled=statistics.mean(x["kl"] * x["weight"] for x in train),
            first_step_grad=steps[0]["grad"],
            first_step_delta=steps[0]["logit_delta"],
            train_tokens_at_cap=sum(len(x["tokens"]) == 192 for x in train),
        )
        assert stats["number"] == 20185088
        audit[arm] = stats
    audit["different_between_a_b"] = sum(
        int(np.count_nonzero(states["a"][n] != states["b"][n])) for n in old
    )
    return audit


def reproduce_variation():
    tags = ["a01", read(R / "formal_pair.json")["tags"]["a"]]
    first, second = [rows(R / t / "result/rollouts.jsonl") for t in tags]
    assert len(first) == len(second) == 128
    assert all(
        all(x[k] == y[k] for k in ("id", "prompt", "teacher", "gold"))
        for x, y in zip(first, second, strict=True)
    )
    u, v = [rows(R / t / "result/responses.jsonl") for t in tags]
    assert len(u) == len(v) == 140
    assert all(
        all(x[k] == y[k] for k in ("id", "prediction", "prompt"))
        for x, y in zip(u, v, strict=True)
    )
    return dict(
        n=140,
        changed_dev=sum(x["tokens"] != y["tokens"] for x, y in zip(u, v)),
        changed_rollouts=sum(x["tokens"] != y["tokens"] for x, y in zip(first, second)),
        initial_sample_same=all(
            x["tokens"] == y["tokens"] for x, y in zip(first[:4], second[:4])
        ),
        old_graded=False,
    )


def score_check(folder):
    summary = read(folder / "paired.json")
    detail = rows(folder / "responses.jsonl")
    assert sha(folder / "responses.jsonl") == summary["files"]["responses"]
    _, dev = load()
    assert len(detail) == len(dev) == 140
    per_id = {k: [] for k in ALL}
    for v, x in zip(detail, dev, strict=True):
        assert v["q"] == qid(x) and v["id"] == x["id"]
        for k in ALL:
            s = v[k]["scores"]
            if s is None:
                per_id[k].append(None)
                continue
            exact = sum(s[name] for name in KEYS[:4]) / 4
            assert exact == v[k]["mean4"] and all(1 <= s[name] <= 5 for name in KEYS)
            per_id[k].append(exact)
    for k in ALL:
        valid = [v for v in per_id[k] if v is not None]
        assert summary["groups"][k]["success"] == len(valid)
        if valid:
            assert math.isclose(
                statistics.mean(valid), summary["groups"][k]["avg"]["mean4"]
            )
    for k, p in summary["pairs"].items():
        a, b = k.split("-")
        delta = [
            x - y
            for x, y in zip(per_id[a], per_id[b])
            if x is not None and y is not None
        ]
        v = p["mean4"]
        assert (
            len(delta)
            == v["compared"]
            == sum(v[field] for field in ("win", "tie", "loss"))
        )
        assert v["win"] == sum(x > 0 for x in delta)
        if delta:
            assert abs(statistics.mean(delta) - v["mean"]) < 1e-10
        if len(delta) == 140:
            grouped = defaultdict(list)
            for x, y in zip(delta, dev):
                grouped[qid(y)].append(x)
            assert len(grouped) == 92
            # Verify the interval from independent chunked draws and scalar cluster sums.
            group_sums = np.array([sum(grouped[t]) for t in sorted(grouped)])
            group_n = np.array([len(grouped[t]) for t in sorted(grouped)])
            generator = np.random.default_rng(42)
            estimates = []
            for _ in range(40):
                idx = generator.choice(92, (500, 92), replace=True)
                estimates.extend(group_sums[idx].sum(1) / group_n[idx].sum(1))
            assert np.allclose(
                np.percentile(estimates, [2.5, 97.5]), v["ci"], rtol=0, atol=1e-13
            )
    return dict(n=140, ids=92, verified=True)


def main(folder):
    repeat()
    p = R / folder
    fields = score_check(p)
    train, dev = load()
    assert not set(map(qid, train)) & set(map(qid, dev))
    assert len(set(map(qid, train))) == 57 and len(set(map(qid, dev))) == 92
    log = dict(
        weights=weight_check(),
        independent_scores=fields,
        variation=reproduce_variation(),
        images=[sum("image_" in header(x) for x in panel) for panel in (train, dev)],
        config=sha(R / "plan.json"),
        protocol=sha(R / "protocol02.json"),
        data=sha(p / "paired.json"),
        code={q.name: sha(q) for q in sorted(SRC.glob("*.py"))},
    )
    dump(p / "audit.json", log)
    print(log["independent_scores"], log["variation"])
    print("update", [(k, log["weights"][k]["saved_effective_delta"]) for k in ARMS])


if __name__ == "__main__":
    main(sys.argv[1])
