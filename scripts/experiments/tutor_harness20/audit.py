"""Offline replay checks, fixed four-class readout, and paired mechanism summaries."""

import math
from statistics import mean

from ..dk_teacher128.evidence import evidence, labels, summarize
from ..opd_evolution_research.content_deck import ARCH, REFERENCE
from ..opd_evolution_research.endpoint import measure
from ..opd_evolution_research.score import paired
from . import ARMS, BASE, DK, LOSS, ORIG_DEV, ROOT, dump, lines, qid, read, rows, sha
from .design import build, encode, ids, tokenizer

CONTRASTS = (
    ("joint", "public"),
    ("brief", "joint"),
    ("select", "brief"),
    ("select", "other"),
    ("select", "joint"),
    ("neutral", "select"),
    ("math", "neutral"),
    ("math", "joint"),
)


def anchored(job, path, data, many=False):
    dest = job / path
    if not dest.exists():
        (lines if many else dump)(dest, data)
    assert (rows if many else read)(dest) == data


def paired_summary(data, a, b):
    out = {}
    for subset, group in [
        ("all", data),
        ("distinct", [x for x in data if x["distinct"]]),
        ("reviewed", [x for x in data if x["kind"] in ("同构", "变式", "步骤")]),
        ("text_only", [x for x in data if not x["image"]]),
        ("with_citation", [x for x in data if x["citation"] in ("outside", "allowed")]),
        ("originally_outside", [x for x in data if x["citation"] == "outside"]),
        ("originally_allowed", [x for x in data if x["citation"] == "allowed"]),
    ]:
        if not group:
            continue
        diffs = []
        for x in group:
            y, z = x["values"][a], x["values"][b]
            change = {
                k: y[k] - z[k]
                for k in (
                    "margin",
                    "correct",
                    "p_yes",
                    "p_no",
                    "p_yes_minus_no",
                    "digit_mass",
                    "fkl",
                )
            }
            diffs.append(dict(q=x["current"], cluster=x["cluster"], **change))
        keys = tuple(change)
        s = paired(diffs, keys, reps=5000, seed=42)
        s.update(
            person_mean={k: mean(d[k] for d in diffs) for k in keys},
            improved=sum(d["margin"] > 0 for d in diffs),
            hurt=sum(d["margin"] < 0 for d in diffs),
            equal=sum(d["margin"] == 0 for d in diffs),
            fixed=sum(d["correct"] == 1 for d in diffs),
            broken=sum(d["correct"] == -1 for d in diffs),
            with_digits=sum(bool(x["digits"]) for x in group),
        )
        out[subset] = s
    return out


def measure_probes(data):
    by_arm = {}
    for a in ARMS:
        people = [x["values"][a] for x in data]
        cited = [x["values"][a] for x in data if x["digits"]]
        by_arm[a] = {
            "n": len(data),
            "correct": sum(y["correct"] for y in people),
            "tied": sum(y["margin"] == 0 for y in people),
            "wrong": sum(y["margin"] < 0 for y in people),
            "margin": mean(y["margin"] for y in people),
            "p_yes": mean(y["p_yes"] for y in people),
            "p_no": mean(y["p_no"] for y in people),
            "fkl": mean(y["fkl"] for y in people),
            "digit_n": len(cited),
            "digit_mass": (mean(y["digit_mass"] for y in cited) if cited else None),
        }
    return {
        "arms": by_arm,
        "contrasts": {a + "_vs_" + b: paired_summary(data, a, b) for a, b in CONTRASTS},
        "ids": len(data),
        "qids": len({x["current"] for x in data}),
        "clusters": len({x["cluster"] for x in data}),
        "interpretation": "Question-equal estimates, cluster bootstrap 5000, seed 42. Person means separate. Ties never positive."
        " Only actual first [id] same-prefix digits with allowed candidates count; digit difference=0 elsewhere."
        " Math choices use a separate controlled prefix. No generation quality or training benefit inferred.",
    }


def probe_check(job, bind, panel, m):
    result = job / "result"
    assert m["bind"] == sha(job / "payload/bind.json") and m["scores_sha"] == sha(
        result / "scores.jsonl"
    )
    assert (
        m["steps"]
        == m["updates"]
        == m["backwards"]
        == m["trainable_during_probe"]
        == m["api"]
        == 0
    )
    assert m["first_logits_equal"] and m["deterministic"] and m["arms"] == list(ARMS)
    ds = rows(DK / "draft01/result/draft.jsonl")
    material = rows(job / "payload/probe.jsonl")
    assert len(material) == 128
    for x, item, d in zip(panel, material, ds, strict=True):
        assert item == dict(
            {
                k: x[k]
                for k in (
                    "id",
                    "messages",
                    "choice",
                    "citation",
                    "trajectory",
                    "lengths",
                )
            },
            archived_public=d["prompt"],
        )
    group = panel[:4] if bind["smoke"] else panel
    scores = rows(result / "scores.jsonl")
    assert len(group) == m["n"] and len(scores) == len(group) * len(ARMS)
    if not bind["smoke"]:
        smoke = rows(ROOT / bind["smoke_verified"] / "result/scores.jsonl")
        assert scores[: 4 * len(ARMS)] == smoke
    n = 0
    samples = []
    for j, x in enumerate(group):
        found = {}
        values = {}
        pub = []
        for i, a in enumerate(ARMS):
            row = scores[j * len(ARMS) + i]
            assert row["id"] == x["id"] and row["arm"] == a and row["row"] == j
            p = encode(x["messages"][a])
            assert row["prompt"] == p and row["trajectory"] == x["trajectory"]
            assert row["math_prefix"] == x["choice"]["tokens"]
            key = tuple(p)
            if key in found:
                saved = found[key]
                assert row == dict(saved, arm=a)
            else:
                n += 1
                assert row["source"] == a
                found[key] = row
            ts = x["trajectory"]
            assert all(
                len(row[k]) == len(ts) and all(math.isfinite(t) for t in row[k])
                for k in ("kl", "raw_grad_norm", "sampled_logp")
            )
            assert (
                min(row["raw_grad_norm"]) >= 0
                and min(row["kl"]) >= -0.001
                and max(row["sampled_logp"]) <= 0.0001
            )
            if a == "public":
                assert max(row["raw_grad_norm"]) == max(map(abs, row["kl"])) == 0
            kl = row["kl"]
            weighted = (sum(kl) + 2 * sum(kl[:8])) / (len(kl) + 2 * min(8, len(kl)))
            assert math.isclose(weighted, row["fkl"], abs_tol=1e-6, rel_tol=1e-5)
            assert math.isclose(mean(kl), row["equal_fkl"], abs_tol=1e-6, rel_tol=1e-5)
            choice = row["choice"]
            assert math.isclose(
                choice["yes"] - choice["no"], choice["margin"], abs_tol=1e-5
            )
            assert math.isclose(
                choice["logp"][0] - choice["logp"][1], choice["margin"], abs_tol=1e-5
            )
            yes, no = [math.exp(v) for v in choice["logp"]]
            assert 0 <= yes + no <= 1.0001
            path = x["citation"]["path"]
            for d, meta in zip(row["digits"], path, strict=True):
                assert d["index"] == meta["index"] and d["ids"] == meta["valid"]
                assert len(d["raw"]) == len(d["ids"]) and 0 <= d["mass"] <= 1.0001
                if a == "public":
                    assert d["public"] == d["mass"]
                else:
                    assert d["public"] == next(
                        f["mass"] for f in pub if f["index"] == d["index"]
                    )
            if a == "public":
                pub = row["digits"]
            values[a] = {
                "margin": choice["margin"],
                "correct": int(choice["margin"] > 0),
                "p_yes": yes,
                "p_no": no,
                "p_yes_minus_no": yes - no,
                "digit_mass": (
                    mean(d["mass"] for d in row["digits"]) if row["digits"] else 0.0
                ),
                "fkl": row["fkl"],
            }
        near = x["rank"]["near"]
        samples.append(
            {
                "id": x["id"],
                "current": x["current"],
                "cluster": x["cluster"],
                "image": x["image"],
                "distinct": near != x["rank"]["other"],
                "kind": x["rank"]["ranks"].get(near, {}).get("kind", "none"),
                "citation": x["citation"]["status"],
                "digits": len(x["citation"]["path"]),
                "values": values,
            }
        )
    assert n == m["unique"] and 2 * n + 3 == m["forwards"]
    anchored(job, "paired.jsonl", samples, True)
    if not bind["smoke"]:
        anchored(job, "paired.json", measure_probes(samples))
    return {
        "n": len(samples),
        "steps": 0,
        "prefixes": n,
        "sha": m["scores_sha"],
        "forwards": m["forwards"],
    }


def fit_check(job, bind, panel, base, dev, m):
    z = job / "result"
    b = LOSS / bind["control"]
    assert (
        sha(b / "verified.json") == bind["control_verified"]
        and read(b / "verified.json")["deterministic"]
    )
    assert bind["method"] == "forward3" and m["arm"] == "joint" and m["params"] == 392
    for fn in ("original.py", "gpu.py", "learn.py", "code.zip", "dev.jsonl"):
        assert sha(b / "payload" / fn) == sha(job / "payload" / fn)
    train = rows(job / "payload/fit.jsonl")
    assert train == [
        dict(x, teacher=t["messages"][bind["treatment"]])
        for x, t in zip(base, panel, strict=True)
    ]
    assert dev == rows(job / "payload/dev.jsonl")
    if bind["smoke"]:
        train = train[:4]
        dev = dev[:4]
    ss = rows(z / "supervision.jsonl")
    steps = rows(z / "steps.jsonl")
    roll = rows(z / "rollouts.jsonl")
    ctr = rows(b / "result/rollouts.jsonl")
    ans = rows(z / "responses.jsonl")
    ref = rows(b / "result/responses.jsonl")
    assert len(ss) == len(steps) == len(train) // 4 == m["steps"] and len(ans) == len(
        ref
    ) == len(dev)
    assert len(m["norms"]) == 196 and all(
        math.isfinite(r["frobenius"]) and r["frobenius"] > 0
        for r in m["norms"].values()
    )
    assert len(ss[0]["checks"]) == 4 and max(ss[0]["checks"]) < 0.012
    for i, (step, g) in enumerate(zip(steps, ss, strict=True)):
        assert (
            step["batch"] == g["step"] == g["number"] == i + 1
            and g["seed"] == 42 + i * 4
        )
        assert (
            step["updated"]
            and step["base_equal"]
            and step["logit_delta"] > 0
            and step["grad"] > 0
        )
        assert (
            g["student_change"] > 0
            and g["teacher_gradients"] == 0
            and g["student_tensors"] == 392
        )
        assert (
            g["deterministic"]
            and g["method"] == "forward3"
            and g["lr"] == 5e-5
            and g["batch"] == 4
        )
        assert g["ce_norm"] > 0 and g["kd_norm"] > 0 and abs(g["cosine"]) <= 1.0001
        assert math.isclose(step["grad"], g["joint_norm"], rel_tol=1e-4)
        assert step["tokens"] == sum(len(t["tokens"]) for t in roll[4 * i : 4 * i + 4])
        assert step["direct_grad"] == roll[4 * i]["kl_gradient"]
    for i, (x, r, c) in enumerate(zip(train, roll, ctr, strict=True)):
        assert (
            r["id"] == x["id"] == c["id"]
            and r["prompt"] == encode(x["public"]) == c["prompt"]
        )
        assert r["teacher"] == encode(x["teacher"]) and r["teacher"] != r["prompt"]
        assert ids(x["content"]) + [151645] == r["gold"] == c["gold"]
        assert r["keep"] == [1] * len(r["gold"]) and 0 < len(r["tokens"]) <= 192
        assert (
            math.isclose(r["weight"], 0.5, abs_tol=3e-8, rel_tol=0)
            and r["weight"] == c["weight"]
        )
        assert math.isclose(r["loss"], r["ce"] + r["weight"] * r["kl"], abs_tol=1e-7)
        assert len(r["ce_gradient"]) == len(r["gold"]) and len(r["kl_gradient"]) == len(
            r["tokens"]
        )
        assert all(math.isfinite(float(v)) for v in r["ce_gradient"] + r["kl_gradient"])
        assert max(r["ce_gradient"]) > 0 and max(r["kl_gradient"]) > 0
        if i < 4:
            assert (
                r["tokens"] == c["tokens"]
                and r["ce"] == c["ce"]
                and r["ce_gradient"] == c["ce_gradient"]
            )
            if r["teacher"] == c["teacher"]:
                assert r["kl_gradient"] == c["kl_gradient"]
    if not bind["smoke"]:
        short = ROOT / bind["smoke_verified"] / "result"
        assert ss[0] == rows(short / "supervision.jsonl")[0] and roll[:4] == rows(
            short / "rollouts.jsonl"
        )
    raw = {v["sample_id"]: v["messages"][1]["content"] for v in rows(ORIG_DEV)}
    by_id = []
    for x, r, c in zip(dev, ans, ref, strict=True):
        assert (
            set(x) == {"id", "public", "prediction"} and r["id"] == x["id"] == c["id"]
        )
        assert (
            r["prediction"] == x["prediction"] == c["prediction"]
            and r["prompt"] == encode(x["public"]) == c["prompt"]
        )
        assert (
            tokenizer().decode(r["tokens"], skip_special_tokens=True) == r["content"]
            and len(r["tokens"]) <= 192
        )
        ev = evidence(x, raw[r["id"]])
        by_id.append(
            {
                "id": x["id"],
                "current": qid(x),
                "control": labels(x, ev, c["content"]),
                "treatment": labels(x, ev, r["content"]),
            }
        )
    assert sha(ARCH / "gold.jsonl") == REFERENCE
    targets = {x["_key"]: x["diagnosis"] for x in rows(ARCH / "gold.jsonl")}
    dg = measure([targets[r["id"]] for r in ans], [r["prediction"] for r in ans])
    anchored(job, "citations.jsonl", by_id, True)
    anchored(
        job,
        "audit.json",
        {
            "diagnosis_fixed_offline": dg,
            "api": 0,
            "content_scored": False,
            "strict_citation": {
                k: summarize([r[k] for r in by_id]) for k in ("control", "treatment")
            },
            "ce_min": min(g["ce_norm"] for g in ss),
            "kd_min": min(g["kd_norm"] for g in ss),
            "teacher_gradients": sum(g["teacher_gradients"] for g in ss),
            "actual_steps": len(ss),
            "first_kl_changed": sum(
                r["kl_gradient"] != c["kl_gradient"]
                for r, c in zip(roll[:4], ctr[:4], strict=True)
            ),
        },
    )
    return {
        "n": len(ans),
        "steps": len(ss),
        "train": len(train),
        "sha": sha(z / "responses.jsonl"),
        "student": sha(z / "adapter/adapter_model.safetensors"),
        "control": b.name,
        "deterministic": True,
        "effective_l2": math.sqrt(
            sum(x["frobenius"] ** 2 for x in m["norms"].values())
        ),
        "online": sum(len(r["tokens"]) for r in roll),
        "ce": sum(len(r["gold"]) for r in roll),
        "empty": sum(not x["content"].strip() for x in ans),
        "cap": sum(len(x["tokens"]) == 192 for x in ans),
    }


def verify(job):
    confirmed = read(job / "prepared.json")
    bind = read(job / "payload/bind.json")
    assert confirmed["bind"] == sha(job / "payload/bind.json")
    assert all(sha(job / "payload" / k) == v for k, v in bind["sha"].items())
    assert confirmed["plan"] == bind["plan"] == sha(job / "plan.json") and confirmed[
        "panel"
    ] == sha(job / "panel.jsonl")
    ck = read(job / "returned.json")
    assert ck["exit"] == 0 and ck["archive"] == sha(job / "return.tar")
    assert all(sha(job / k) == v for k, v in ck["files"].items())
    m = read(job / "result/done.json")
    assert (
        m["teacher"] == bind["parent"] == BASE
        and m["seed"] == 42
        and m["smoke"] == bind["smoke"]
    )
    assert m["arm"] == bind["arm"] and m["peak"] > 0
    panel, base, dev, stats = build()
    assert panel == rows(job / "panel.jsonl")
    assert stats == read(job / "preflight.json")
    info = (
        probe_check(job, bind, panel, m)
        if bind["kind"] == "probe"
        else fit_check(job, bind, panel, base, dev, m)
    )
    verified = dict(
        **confirmed,
        **info,
        teacher=BASE,
        api=0,
        passed=True,
        seconds=m["seconds"],
        gpu=m["gpu"],
        peak=m["peak"],
    )
    anchored(job, "verified.json", verified)
    return verified
