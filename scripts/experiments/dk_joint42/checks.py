import math

from ..opd_evolution_research.content_deck import ARCH, REFERENCE
from ..opd_evolution_research.endpoint import measure
from . import CFG, OLD, PIN, START, TEACHER, R, dump, load, read, rows, sha


def verify(job, arm, short):
    load()
    m = read(job / "returned.json")
    assert m["exit"] == 0 and sha(job / "return.tar") == m["archive"]
    for f, h in m["files"].items():
        assert sha(job / f) == h, f
    p = job / "payload"
    cfg = read(p / "bind.json")
    det = cfg.get("deterministic", False)
    if det:
        policy = read(R / "protocol02.json")
        assert cfg["protocol"] == sha(R / "protocol02.json")
        assert sha(p / "deterministic.py") == policy["source"]
        assert job.name in (policy["smoke"][arm] if short else [policy["formal"][arm]])
        fingerprint = read(job / "result/step1.json")
        assert fingerprint["deterministic"] and fingerprint["numel"] == 20185088
        assert fingerprint["params"] == 392 and fingerprint["cublas"] == ":4096:8"
    assert cfg["start"] == START and cfg["teacher"] == TEACHER and cfg["config"] == CFG
    assert (
        cfg["plan"] == sha(R / "plan.json")
        and cfg["arm"] == arm
        and cfg["smoke"] == short
    )
    for k, h in cfg["sha"].items():
        assert sha(p / k) == h
    assert sha(p / "fit.jsonl") == sha(R / (arm + ".jsonl"))
    assert sha(p / "dev.jsonl") == sha(R / "dev.jsonl")
    assert sha(p / "gpu.py") == read(R / "plan.json")["gpu"]
    d = job / "result"
    log = read(d / "done.json")
    assert (
        log["arm"] == arm
        and log["smoke"] == short
        and log["parent"] == START
        and log["teacher"] == TEACHER
    )
    assert log["lr"] == 5e-5 and log["weight_decay"] == 0 and log["seed"] == 42
    assert log["student"] == sha(d / "adapter/adapter_model.safetensors") and log[
        "student"
    ] not in (START, TEACHER)
    assert log["reload"] and log["params"] == 392 and len(log["norms"]) == 196
    norms = [u["frobenius"] for u in log["norms"].values()]
    assert all(0 < v < float("inf") for v in norms)
    n = 4 if short else 128
    r = rows(d / "rollouts.jsonl")
    s = rows(d / "steps.jsonl")
    a = rows(d / "responses.jsonl")
    assert len(s) == log["steps"] == n // 4 and len(r) == n
    orig = OLD / "joint01/result/rollouts.jsonl"
    demo = OLD / "demo01/result/rollouts.jsonl"
    assert sha(orig) == PIN[orig] and sha(demo) == PIN[demo]
    for x, y, z in zip(r, rows(orig)[:n], rows(demo)[:n], strict=True):
        assert x["id"] == y["id"] == z["id"]
        assert (
            x["prompt"] == y["prompt"] == z["prompt"]
            and x["teacher"] == y["teacher"] != x["prompt"]
        )
        assert x["gold"] == (y["gold"] if arm == "a" else z["tokens"])
        assert x["gold"][-1] == log["tokenizer_eos"] and x["keep"] == [1] * len(
            x["gold"]
        )
        assert 0 < len(x["tokens"]) <= 192 and math.isclose(
            x["weight"], 0.5, rel_tol=0, abs_tol=3e-8
        )
        for k, t in [("ce_gradient", "gold"), ("kl_gradient", "tokens")]:
            assert (
                len(x[k]) == len(x[t])
                and max(x[k]) > 0
                and all(math.isfinite(v) for v in x[k])
            )
        assert math.isclose(
            x["loss"], x["ce"] + x["weight"] * x["kl"]
        ) and math.isfinite(x["loss"])
    for i, x in enumerate(s):
        assert (
            x["updated"]
            and x["base_equal"]
            and x["batch"] == i + 1
            and x["active_groups"] == 4
        )
        assert 0 < x["grad"] < float("inf") and 0 < x["logit_delta"] < float("inf")
        assert x["direct_grad"] == r[4 * i]["kl_gradient"]
        assert x["tokens"] == sum(len(t["tokens"]) for t in r[4 * i : 4 * i + 4])
    baseline = rows(R / "baseline.jsonl")[: 4 if short else 140]
    if short:
        for x, y in zip(rows(d / "before.jsonl"), baseline, strict=True):
            assert all(x[k] == y[k] for k in x), "before update != 3.191"
    else:
        from .replay import compare

        pilot = (
            R
            / read(R / ("det_pair.json" if det else "smoke_pair.json"))["tags"][arm]
            / "result"
        )
        replay = compare(pilot, r[:4], s[0])
        if det:
            assert replay["step_bitwise_equal"]
            assert read(pilot / "step1.json") == fingerprint
        if not replay["step_bitwise_equal"]:
            review = read(job / "first_review.json")
            assert review["accepted_as_single_run"] and review["reviewer"]
            assert review["measurements"] == replay["measurements"]
            early = job / review["folder"] / "first.jsonl"
            assert sha(early) == review["sha"] and rows(early) == r[:4] + s[:1]
        if not (job / "first_replay.json").exists():
            dump(job / "first_replay.json", replay)
        assert read(job / "first_replay.json") == replay
    for x, y in zip(a, baseline, strict=True):
        assert (
            all(x[k] == y[k] for k in ("id", "prediction", "prompt"))
            and len(x["tokens"]) <= 192
        )
    assert sha(ARCH / "gold.jsonl") == REFERENCE
    ref = {x["_key"]: x for x in rows(ARCH / "gold.jsonl")}
    diag = measure([ref[x["id"]]["diagnosis"] for x in a], [x["prediction"] for x in a])
    stops = log["stops"]
    if isinstance(stops, int):
        stops = [stops]
    report = dict(
        arm=arm,
        sha=sha(d / "responses.jsonl"),
        student=log["student"],
        teacher=TEACHER,
        start=START,
        steps=len(s),
        n=len(a),
        grad_min=min(x["grad"] for x in s),
        grad_max=max(x["grad"] for x in s),
        ce=sum(len(x["gold"]) for x in r),
        online=sum(len(x["tokens"]) for x in r),
        ce_nonzero=sum(v > 0 for x in r for v in x["ce_gradient"]),
        kl_nonzero=sum(v > 0 for x in r for v in x["kl_gradient"]),
        l2=math.sqrt(sum(v * v for v in norms)),
        empty=sum(not x["content"].strip() for x in a),
        cap=sum(len(x["tokens"]) == 192 for x in a),
        no_stop=sum(not x["tokens"] or x["tokens"][-1] not in stops for x in a),
        diagnosis_fixed_offline=diag,
        api=0,
        seconds=log["seconds"],
    )
    if not (job / "verified.json").exists():
        dump(job / "verified.json", report)
    assert read(job / "verified.json") == report
    return report


def repeat():
    policy = read(R / "protocol02.json")
    refs = {}
    import numpy as np
    from safetensors.numpy import load_file

    for k, (x, y) in policy["smoke"].items():
        for t in (x, y):
            verify(R / t, k, True)
        left, right = (R / t / "result" for t in (x, y))
        for name in (
            "step1.json",
            "before.jsonl",
            "responses.jsonl",
            "steps.jsonl",
            "rollouts.jsonl",
        ):
            assert sha(left / name) == sha(right / name), (k, name)
        f, g = (
            load_file(str(t / "adapter/adapter_model.safetensors"))
            for t in (left, right)
        )
        assert len(f) == 392 and f.keys() == g.keys()
        assert all(np.array_equal(f[n], g[n]) for n in f)
        assert sum(x.size for x in f.values()) == 20185088
        refs[k] = sha(R / y / "verified.json")
    pair(policy["smoke"]["a"][0], policy["smoke"]["b"][0], True, refs)


def pair(a, b, short, repeated=None):
    tags = dict(a=a, b=b)
    results = {k: verify(R / tag, k, short) for k, tag in tags.items()}
    assert results["a"]["student"] != results["b"]["student"]
    left, right = [rows(R / tag / "result/rollouts.jsonl") for tag in (a, b)]
    for x, y in zip(left[:4], right[:4], strict=True):
        for k in ("id", "prompt", "teacher", "tokens", "kl", "kl_gradient"):
            assert x[k] == y[k], k
    changes = sum(x["gold"] != y["gold"] for x, y in zip(left, right, strict=True))
    assert changes == (4 if short else 115)
    assert (
        results["a"]["diagnosis_fixed_offline"]
        == results["b"]["diagnosis_fixed_offline"]
    )
    doc = dict(
        matched=True,
        tags=tags,
        changes=changes,
        first_batch_equal_kl=True,
        sha={k: sha(R / tag / "verified.json") for k, tag in tags.items()},
    )
    if not short:
        assert tags == read(R / "protocol02.json")["formal"]
    if repeated:
        doc["repeated"] = repeated
    dest = R / (
        "det_pair.json"
        if repeated
        else "smoke_pair.json"
        if short
        else "formal_pair.json"
    )
    if not dest.exists():
        dump(dest, doc)
    assert read(dest) == doc
    print(doc)


if __name__ == "__main__":
    import sys

    assert sys.argv[1] in ("short", "formal")
    pair(sys.argv[2], sys.argv[3], sys.argv[1] == "short")
