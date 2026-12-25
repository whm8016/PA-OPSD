"""Reconstruct the exact intervention, blind labels and paired contrasts on CPU."""

import math
from collections import Counter
from statistics import mean

from ..opd_evolution_research.score import paired
from ..tutor_harness20.audit import anchored
from ..tutor_harness20.design import encode
from ..tutor_harness20.observed import ROLE
from . import ARMS, CONTRASTS, LABELS, PRIMARY, PROBE, d
from .__main__ import plan, receipt_ok, stage
from .design import build, payload


def validate(row, x, pub):
    seq = x["trajectory"]
    assert row["trajectory"] == seq and row["math_prefix"] == x["choice"]["tokens"]
    assert row["prompt"] == encode(x["messages"][row["arm"]])
    assert len(row["prompt"]) == x["lengths"][row["arm"]]
    for key in ("sampled_logp", "raw_grad_norm", "kl"):
        assert len(row[key]) == len(seq) and all(math.isfinite(v) for v in row[key])
    assert max(row["sampled_logp"]) <= 1e-4 and min(row["raw_grad_norm"]) >= 0
    kl = row["kl"]
    assert min(kl) >= -1e-3
    if row["arm"] == "public":
        assert not any(kl + row["raw_grad_norm"])
    assert math.isclose(mean(kl), row["equal_fkl"], rel_tol=1e-5, abs_tol=1e-6)
    w = (sum(kl) + 2 * sum(kl[:8])) / (len(kl) + 2 * min(8, len(kl)))
    assert math.isclose(w, row["fkl"], rel_tol=1e-5, abs_tol=1e-6)
    ch = row["choice"]
    assert math.isclose(ch["yes"] - ch["no"], ch["margin"], abs_tol=1e-5)
    assert math.isclose(ch["logp"][0] - ch["logp"][1], ch["margin"], abs_tol=1e-5)
    assert 0 <= sum(math.exp(z) for z in ch["logp"]) <= 1.0001
    for actual, meta, b in zip(
        row["digits"], x["citation"]["path"], pub["digits"], strict=True
    ):
        assert actual["index"] == meta["index"] and actual["ids"] == meta["valid"]
        assert meta["observed"] == seq[meta["index"]]
        assert actual["public"] == b["mass"]
        assert len(actual["raw"]) == len(actual["ids"]) and all(
            math.isfinite(z) for z in actual["raw"]
        )
        assert 0 <= actual["mass"] <= 1.0001
        sampled = math.exp(row["sampled_logp"][meta["index"]])
        if meta["observed"] in meta["valid"]:
            assert sampled <= actual["mass"] + 1e-5
        else:
            assert sampled + actual["mass"] <= 1.0001


def readout(row, label, scope):
    marker = label["anchor"]
    if marker:
        j = slice(marker["begin"], marker["end"])
        assert row["trajectory"][j] == marker["ids"]
        p = math.exp(sum(row["sampled_logp"][j]))
    else:
        assert ROLE[label["label"]] == 0
        p = 0.0
    ds = row["digits"]
    diverged = scope in ("visible_wrong", "off_missing", "off_equal")
    assert bool(ds) == (diverged or scope == "allowed")
    branch = ds[-1] if diverged else None
    if diverged:
        assert row["trajectory"][branch["index"]] not in branch["ids"]
    return {
        "digit": mean(z["mass"] for z in ds) if ds else 0.0,
        "first_off_allowed": branch["mass"] if branch else 0.0,
        "first_off_sampled": math.exp(row["sampled_logp"][branch["index"]])
        if branch
        else 0.0,
        "math_margin": row["choice"]["margin"],
        "math_win": int(row["choice"]["margin"] > 0),
        "observed_p": p,
        "observed_signed": ROLE[label["label"]] * p,
        "fkl": row["fkl"],
    }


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
            if arm in ("public", "joint", "select"):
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


def groups(data):
    matched = [x for x in data if x["match"]["count"]]
    return {
        "all": data,
        "matched": matched,
        "matched_one": [x for x in matched if x["match"]["count"] == 1],
        "matched_at_most_16": [x for x in matched if x["match"]["length_gap"] <= 16],
        "matched_within_day": [
            x
            for x in matched
            if x["match"]["time_gap_seconds"] <= 86400 * x["match"]["count"]
        ],
        "matched_without_mixed": [
            x
            for x in matched
            if not any(r["mixed_history"] for r in x["records"].values())
        ],
        "matched_adjacent_wrong": [
            x
            for x in matched
            if any(x["records"][q]["adjacent"] for q in x["removed"]["Wm"])
        ],
        "W_related": [x for x in data if x["lost_related"]["W"]],
        "Wm_related": [x for x in data if x["lost_related"]["Wm"]],
        "Wm_no_reviewed_relation": [x for x in matched if not x["lost_related"]["Wm"]],
        "measurable": [x for x in data if x["digits"]],
        "matched_measurable": [x for x in matched if x["digits"]],
        "first_success": [x for x in data if x["scope"] == "allowed"],
        "first_outside_success": [
            x
            for x in data
            if x["scope"] in ("off_missing", "off_equal", "visible_wrong")
        ],
        "first_visible_wrong": [x for x in data if x["scope"] == "visible_wrong"],
        "first_visible_wrong_pruned": [
            x
            for x in data
            if x["scope"] == "visible_wrong" and x["first"] in x["removed"]["Wm"]
        ],
        "first_off_card": [
            x for x in data if x["scope"] in ("off_missing", "off_equal")
        ],
        "natural_wrong": [x for x in data if x["label"] == "wrong"],
        "natural_right": [x for x in data if x["label"] == "right"],
        "natural_measured": [x for x in data if ROLE[x["label"]]],
        "text_only": [x for x in data if not x["image"]],
    }


def estimate(g, a, b):
    # Off-path measures are conditional on a first error. Never convert absence
    # of an off-path position to an apparent observed value in a subgroup.
    keys = ["digit", "math_margin", "math_win", "observed_signed"]
    if all(x["scope"] in ("visible_wrong", "off_equal", "off_missing") for x in g):
        keys += ["first_off_allowed", "first_off_sampled"]
    ds = []
    for x in g:
        v = x["values"]
        delta = {k: v[a][k] - v[b][k] for k in keys}
        if (a, b) == ("W", "joint"):
            delta["over_half"] = delta["digit"] - 0.5 * (
                v["select"]["digit"] - v["joint"]["digit"]
            )
        ds.append(dict(ordinal=x["ordinal"], q=x["q"], cluster=x["cluster"], **delta))
    keys = tuple(delta)
    q = paired(ds, keys, reps=5000, seed=42)
    per = paired([dict(x, q=str(x["ordinal"])) for x in ds], keys, reps=5000, seed=42)
    for k in keys:
        assert math.isclose(per["mean"][k], mean(x[k] for x in ds), abs_tol=1e-10)
    return {
        **q,
        "person_mean": per["mean"],
        "person_ci95": per["ci95"],
        "n_measurable": sum(bool(x["digits"]) for x in g),
        "n_math_marked": sum(bool(x["marker"]) for x in g),
        "n_changed_prompt": sum(
            x["lengths"][a] != x["lengths"][b]
            or (
                a in x["removed"]
                and b in x["removed"]
                and x["removed"][a] != x["removed"][b]
            )
            for x in g
        ),
        "directions": {
            k: {
                "up": sum(x[k] > 0 for x in ds),
                "down": sum(x[k] < 0 for x in ds),
                "same": sum(x[k] == 0 for x in ds),
            }
            for k in keys
        },
    }


def summarize(data):
    assert len(data) == 128
    gs = {k: g for k, g in groups(data).items() if g}
    counts = {k: len(g) for k, g in gs.items()}
    assert (
        counts["matched"] == 93
        and counts["measurable"] == 92
        and counts["first_visible_wrong"] == 15
    )
    assert counts["natural_wrong"] == 37 and counts["natural_right"] == 73
    pairs = {
        a + "_vs_" + b: {key: estimate(g, a, b) for key, g in gs.items()}
        for a, b in CONTRASTS
    }
    for base in ("mean", "person_mean"):
        for name in gs:
            change = {k: report[name][base]["digit"] for k, report in pairs.items()}
            assert math.isclose(
                change["W_vs_joint"] + change["select_vs_W"],
                change["select_vs_joint"],
                abs_tol=1e-10,
            )
    return {
        "primary": "_vs_".join(PRIMARY) + "/all/mean/digit",
        "n": 128,
        "groups": counts,
        "contrasts": pairs,
        "arms": {
            a: {
                "math_win": sum(x["values"][a]["math_win"] for x in data),
                "math_tie": sum(x["values"][a]["math_margin"] == 0 for x in data),
                "digit_mean": mean(x["values"][a]["digit"] for x in gs["measurable"]),
                "visible_wrong_first_off": mean(
                    x["values"][a]["first_off_allowed"]
                    for x in gs["first_visible_wrong"]
                ),
                "label_n": dict(Counter(x["label"] for x in data)),
            }
            for a in ARMS
        },
        "notes": "All includes zero differences where not measurable. Equal question then 53 stem-cluster bootstrap, "
        "5000 replicates, seed42. person_mean is the equal-student sensitivity on the same rows. "
        "For W vs joint, over_half = (W-joint) - 0.5*(select-joint) on digit. "
        "A conditional probability is not a new generation. Observed sign is +right/-wrong. "
        "Source D informed the question, secondary contrasts and subgroups are descriptive.",
    }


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
        and bind["treatment"] == prep["treatment"] == "prune"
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
        D_exact_rows=3 * len(material),
    )
    anchored(job, "verified.json", verified)
    return verified
