"""Standalone acceptance for the mirror order, reusing original metric implementations."""

from ..tutor_harness20.audit import anchored
from ..tutor_prune20 import ARMS, LABELS, PROBE, d
from ..tutor_prune20.audit import readout, summarize, validate
from ..tutor_prune20.design import payload
from .__main__ import plan, receipt_ok, stage
from .design import build


def collect(panel, scores):
    n = len(panel)
    assert n in (4, 128) and len(scores) == n * len(ARMS)
    frozen = d.read(LABELS / "frozen.json")
    assert frozen["labels"] == d.sha(LABELS / "labels.jsonl") and frozen[
        "panel"
    ] == d.sha(PROBE / "panel.jsonl")
    labels = d.rows(LABELS / "labels.jsonl")
    prior = {
        (r["id"], r["arm"]): r
        for r in d.rows(PROBE / "result/scores.jsonl")
        if r["arm"] in ARMS
    }
    assert len(prior) == 384
    result = []
    total = 0
    for j, x in enumerate(panel):
        label = labels[j]
        assert (
            label["index"] == j
            and label["id"] == x["id"]
            and label["q"] == x["current"]
        )
        cache = {}
        vals = {}
        public = scores[j * len(ARMS)]
        for k, arm in enumerate(ARMS):
            row = scores[j * len(ARMS) + k]
            assert row["id"] == x["id"] and row["row"] == j and row["arm"] == arm
            validate(row, x, public)
            key = tuple(row["prompt"])
            if key in cache:
                assert row == dict(cache[key], arm=arm)
            else:
                assert row["source"] == arm
                cache[key] = row
                total += 1
            if arm == "public" or (
                len(x["records"]) == 1 and arm in ("joint", "select")
            ):
                # The old D replay can have a different cache owner for the same prompt.
                ref = prior[x["id"], arm]
                assert row == dict(ref, source=row["source"]), (
                    j,
                    arm,
                    "D replay differs",
                )
            vals[arm] = readout(row, label, x["first_scope"])
        assert (vals["Wm"] == vals["Rm"] == vals["joint"]) or x["match"]["count"] > 0
        result.append(
            {
                "id": x["id"],
                "ordinal": j + 1,
                "q": x["current"],
                "cluster": x["cluster"],
                "image": x["image"],
                "match": x["match"],
                "lengths": x["lengths"],
                "removed": x["removed"],
                "lost_related": x["lost_related"],
                "records": x["records"],
                "first": x["citation"].get("emitted"),
                "scope": x["first_scope"],
                "neighbor": x["neighbor"],
                "digits": len(x["citation"]["path"]),
                "label": label["label"],
                "marker": label["anchor"],
                "values": vals,
            }
        )
    return result, total


def verify(job):
    assert __debug__
    p = job / "payload"
    r = job / "result"
    prep = d.read(job / "prepared.json")
    bind = d.read(p / "bind.json")
    assert prep["bind"] == d.sha(p / "bind.json") and prep["plan"] == bind[
        "plan"
    ] == d.sha(job / "plan.json")
    assert (
        prep["panel"] == d.sha(job / "panel.jsonl") and prep["smoke"] == bind["smoke"]
    )
    assert (
        bind["arm"] == bind["kind"] == prep["kind"] == "probe"
        and bind["treatment"] == prep["treatment"] == "reversed"
    )
    assert set(bind["sha"]) == {"probe.jsonl", "gpu.py", "code.zip"}
    assert all(d.sha(p / k) == h for k, h in bind["sha"].items())
    assert d.sha(p / "gpu.py") == d.sha(PROBE / "payload/gpu.py") and d.sha(
        p / "code.zip"
    ) == d.sha(d.J / "payload/code.zip")
    receipt = d.read(job / "returned.json")
    assert receipt["exit"] == 0 and receipt["archive"] == d.sha(job / "return.tar")
    assert {"result/done.json", "result/scores.jsonl"} <= receipt["files"].keys()
    assert all(d.sha(job / k) == h for k, h in receipt["files"].items())
    meta = d.read(r / "done.json")
    assert meta["teacher"] == bind["parent"] == d.BASE and meta["arm"] == "probe"
    assert meta["smoke"] == prep["smoke"] and meta["seed"] == 42 and meta["peak"] > 0
    assert meta["bind"] == prep["bind"] and meta["scores_sha"] == d.sha(
        r / "scores.jsonl"
    )
    assert (
        meta["steps"]
        == meta["updates"]
        == meta["backwards"]
        == meta["trainable_during_probe"]
        == meta["api"]
        == 0
    )
    assert (
        meta["first_logits_equal"]
        and meta["deterministic"]
        and meta["arms"] == bind["arms"] == list(ARMS)
    )
    panel, stats = build()
    assert panel == d.rows(job / "panel.jsonl") and stats == d.read(
        job / "preflight.json"
    )
    assert payload(panel) == d.rows(p / "probe.jsonl")
    assert plan(bind["smoke"], panel) == d.read(job / "plan.json")
    scores = d.rows(r / "scores.jsonl")
    if bind["smoke"]:
        panel = panel[:4]
    else:
        smoke = stage(bind["smoke_verified"])
        assert receipt_ok(smoke, bind)
        assert scores[: 4 * len(ARMS)] == d.rows(smoke / "result/scores.jsonl")
    material, unique = collect(panel, scores)
    assert (
        unique == meta["unique"]
        and meta["forwards"] == 2 * unique + 3
        and meta["n"] == len(material)
    )
    assert (
        meta["forwards"]
        == stats["smoke_forwards" if bind["smoke"] else "full_forwards"]
    )
    anchored(job, "paired.jsonl", material, True)
    if not bind["smoke"]:
        anchored(job, "paired.json", summarize(material))
    verified = dict(
        **prep,
        n=len(material),
        steps=0,
        api=0,
        teacher=d.BASE,
        prefixes=unique,
        forwards=meta["forwards"],
        sha=meta["scores_sha"],
        passed=True,
        seconds=meta["seconds"],
        gpu=meta["gpu"],
        peak=meta["peak"],
        D_exact_rows=len(material) + 2 * sum(len(x["records"]) == 1 for x in panel),
    )
    anchored(job, "verified.json", verified)
    return verified
