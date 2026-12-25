import math

from ..opd_evolution_research.content_deck import ARCH, REFERENCE
from ..opd_evolution_research.endpoint import measure
from . import R, dump, load, read, rows, sha


def check_train(job, arm, smoke):
    f, d = load()
    train = rows(R / (arm + ".jsonl"))
    assert len(train) == 128 and all(
        all(x[k] == y[k] for k in ("id", "public", "prediction"))
        for x, y in zip(f, train)
    )
    assert (
        rows(job / "payload/fit.jsonl") == train
        and rows(job / "payload/dev.jsonl") == d
    )
    if smoke:
        train, d = train[:4], d[:4]
    result = job / "result"
    done = read(result / "done.json")
    s = rows(result / "steps.jsonl")
    r = rows(result / "rollouts.jsonl")
    a = rows(result / "responses.jsonl")
    assert (
        done["params"] == 392
        and len(done["norms"]) == 196
        and all(x["frobenius"] > 0 for x in done["norms"].values())
    )
    assert len(s) == done["steps"] == len(train) // 4
    assert [x["id"] for x in r] == [x["id"] for x in train]
    assert all(
        x["base_equal"]
        and x["updated"]
        and x["active_groups"] == 4
        and x["logit_delta"] > 0
        and max(x["direct_grad"]) > 0
        and math.isfinite(x["grad"])
        and x["grad"] > 0
        for x in s
    )
    assert all(
        len(x["direct_grad"]) == len(r[i * 4]["tokens"]) for i, x in enumerate(s)
    )
    assert [x["prompt"] for x in r] == [
        x["prompt"] for x in rows(R / "draft.jsonl")[: len(r)]
    ]
    assert all(x["tokens"] and math.isfinite(x["loss"]) for x in r)
    joint = arm in ["joint", "feedback"]
    if joint:
        assert all(
            x["prompt"] != x["teacher"]
            and x["keep"] == [1] * len(x["gold"])
            and math.isclose(x["weight"], 0.5, rel_tol=0, abs_tol=3e-8)
            and len(x["gold"]) == len(x["ce_gradient"])
            and max(x["ce_gradient"]) > 0
            and len(x["kl_gradient"]) == len(x["tokens"])
            and max(x["kl_gradient"]) > 0
            for x in r
        )
        ce = rows(
            R
            / ("smoke_continue01" if smoke else "continue01")
            / "result/rollouts.jsonl"
        )
        assert [x["tokens"] for x in ce] == [x["gold"] for x in r]
        if arm == "feedback":
            base = rows(
                R / ("smoke_joint01" if smoke else "joint01") / "result/rollouts.jsonl"
            )
            flags = rows(R / "feedback_source.jsonl")[: len(train)]
            assert [x["teacher"] != y["teacher"] for x, y in zip(r, base)] == [
                x["used"] for x in flags
            ]
    else:
        assert not any("teacher" in x for x in r)
    assert [(x["id"], x["prediction"]) for x in a] == [
        (x["id"], x["prediction"]) for x in d
    ]
    if arm != "continue":
        ref = rows(
            R
            / ("smoke_continue01" if smoke else "continue01")
            / "result/responses.jsonl"
        )
        assert [x["prompt"] for x in ref] == [x["prompt"] for x in a]
    assert sha(ARCH / "gold.jsonl") == REFERENCE
    ref = {x["_key"]: x for x in rows(ARCH / "gold.jsonl")}
    diag = measure([ref[x["id"]]["diagnosis"] for x in a], [x["prediction"] for x in a])
    report = dict(
        diagnosis_fixed_offline=diag,
        api=0,
        student=sha(result / "adapter/adapter_model.safetensors"),
        grad_min=min(x["grad"] for x in s),
        grad_max=max(x["grad"] for x in s),
        step_norm_min=min(x["logit_delta"] for x in s),
        targets=sum(len(x["gold" if joint else "tokens"]) for x in r),
        online=sum(len(x["tokens"]) for x in r) if joint else 0,
        cap=sum(len(x["tokens"]) == 192 for x in a),
    )
    if not (job / "audit.json").exists():
        dump(job / "audit.json", report)
    assert read(job / "audit.json") == report
