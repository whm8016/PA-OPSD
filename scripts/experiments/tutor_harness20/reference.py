"""Audit cited question IDs against original 199-event histories and archived CE positions."""

import hashlib
import re
import shutil
import sys
from collections import Counter

from ..dk_teacher128 import load
from ..dk_teacher128.evidence import evidence, labels
from . import ORIG_DEV, RAW, ROOT, SRC, J, dump, header, lines, qid, read, rows, sha
from .__main__ import log, stage
from .design import parse_history, tokenizer, visible

CITATION = re.compile(r"[\[【]\s*([0-9]+)\s*[\]】]")


def inspect_history(dataset, source):
    population = {}
    for x in dataset:
        key = x["id"]
        full = source[key]
        question, history = parse_history(full)
        assert header(x).removeprefix("当前题\n") == question
        assert len(history) == 199
        cut = question.split("时间: ")[-1].splitlines()[0]
        history_hash = hashlib.sha256(
            full.split("### CURRENT QUESTION")[0].encode()
        ).hexdigest()
        stem = question.split("\n知识点: ")[0].split("\n", 1)[1].split(": ", 1)[1]
        population[key] = {
            "id": key,
            "student": key.split("|")[0],
            "qid": qid(x),
            "when": cut,
            "same_time": sum(t == cut for q, body, t, r in history),
            "future": sum(t > cut for q, body, t, r in history),
            "prior_same_id": sum(t < cut and q == qid(x) for q, body, t, r in history),
            "history": history_hash,
            "stem": hashlib.sha256(stem.encode()).hexdigest(),
            "card": len(visible(x)),
        }
        assert all(
            h.split("时间: ")[-1].splitlines()[0] < cut
            and q != qid(x)
            and h in full.split("### CURRENT QUESTION")[0]
            for q, h in visible(x).items()
        )
    assert len(population) == len(dataset)
    return population


def summarize_population(population):
    return {
        k: sum(x[k] for x in population.values())
        for k in ["same_time", "future", "prior_same_id", "card"]
    }


def ref_rows(person, source, p):
    key = person["id"]
    current = p["qid"]
    _, events = parse_history(source[key])
    cut = p["when"]
    assert current == qid(person)
    return {
        q: [
            {
                "position": i,
                "time": t,
                "answer": r,
                "when": ("before" if t < cut else "equal" if t == cut else "later"),
            }
            for i, (old, body, t, r) in enumerate(events, 1)
            if old == q
        ]
        for q in {v[0] for v in events}
    }


def locate_refs(x, seq, events):
    ref = x["content"]
    enc = tokenizer().encode(ref, add_special_tokens=False)
    assert seq["gold"] == enc.ids + [151645] and seq["keep"] == [1] * len(seq["gold"])
    assert seq["id"] == x["id"]
    found = []
    for m in CITATION.finditer(ref):
        old = m.group(1)
        a, b = m.span(1)
        positions = [j for j, (l, r) in enumerate(enc.offsets) if l < b and a < r]
        assert len(positions) == len(old) and all(
            enc.offsets[j] == (a + i, a + i + 1) for i, j in enumerate(positions)
        )
        assert all(
            tokenizer().decode([seq["gold"][j]]) == old[i]
            for i, j in enumerate(positions)
        )
        history = events.get(old, [])
        earlier = [e for e in history if e["when"] == "before"]
        tied = [e for e in history if e["when"] == "equal"]
        assert not any(e["when"] == "later" for e in history)
        if old == qid(x):
            category = "current"
        elif old in x["good"]:
            category = "visible_success"
        elif old in x["visible"]:
            category = "visible_other"
        elif earlier:
            category = "outside_earlier"
        elif tied:
            category = "outside_tie"
        else:
            category = "missing"
        found.append(
            {
                "qid": old,
                "category": category,
                "events": history,
                "offset": [a, b],
                "positions": positions,
                "digits": [seq["gold"][j] for j in positions],
                "gradient_norm": [seq["ce_gradient"][j] for j in positions],
                "fragment": ref[max(0, a - 12) : b + 14],
            }
        )
    return found


def summarize_refs(data):
    eligible = [x for x in data if x["outside"]]
    union = Counter(x["outside_group"] for x in data)
    demo_violations = [
        x["ordinal"] for x in data if set(x["demo_old"]) - set(x["good"])
    ]
    groups = {}
    for name in (
        "visible_success",
        "visible_other",
        "outside_earlier",
        "outside_tie",
        "missing",
        "current",
    ):
        refs = [
            (x["ordinal"], r) for x in data for r in x["refs"] if r["category"] == name
        ]
        distinct = {(i, r["qid"]): r for i, r in refs}
        norms = [g for i, r in refs for g in r["gradient_norm"]]
        verdicts = Counter(
            "".join(sorted({e["answer"] for e in r["events"]})) or "none"
            for r in distinct.values()
        )
        groups[name] = {
            "people": len({i for i, r in refs}),
            "questions": len({r["qid"] for i, r in refs}),
            "person_by_old": len(distinct),
            "multiple_occurrences": len(refs),
            "original_answers": dict(verdicts),
            "digit_tokens": len(norms),
            "digits_with_nonzero_ce": sum(g > 0 for g in norms),
            "min_norm": min(norms, default=None),
        }
    return {
        "fit": len(data),
        "has_old": sum(bool(x["ce_old"]) for x in data),
        "any_old_not_on_success_list": sum(
            bool(set(x["ce_old"]) - set(x["good"])) for x in data
        ),
        "any_outside": len(eligible),
        "exclusive": dict(union),
        "any_prior": sum(bool(x["before"]) for x in data),
        "any_tie": sum(bool(x["equal"]) for x in data),
        "any_missing": sum(bool(x["missing"]) for x in data),
        "all_in_archive": sum(not x["missing"] for x in eligible),
        "by_kind": groups,
        "demo_old": sum(bool(x["demo_old"]) for x in data),
        "demo_not_on_success_list": demo_violations,
        "demo_with_success_other_than_selected": sum(
            bool(set(x["demo_old"]) - {x["selected"]}) for x in data
        ),
        "mixed": [x["ordinal"] for x in data if x["outside_group"] == "mixed"],
    }


def run(job):
    job.mkdir(parents=True, exist_ok=False)
    log(job, "start")
    shutil.copyfile(SRC / "reference.py", job / "reference.py")
    fixed = ROOT / "probe_smoke01"
    p = fixed / "panel.jsonl"
    assert sha(p) == read(fixed / "prepared.json")["panel"]
    hashes = read(fixed / "plan.json")["sources"]
    originals = [RAW, ORIG_DEV, J / "result/rollouts.jsonl"]
    assert all(sha(f) == hashes[f.as_posix()] for f in originals)
    fit, dev = load()
    raw, raw_dev = [
        {r["sample_id"]: r["messages"][1]["content"] for r in rows(f)}
        for f in (RAW, ORIG_DEV)
    ]
    population = inspect_history(fit, raw)
    held = inspect_history(dev, raw_dev)
    intersections = {
        k: len({r[k] for r in population.values()} & {r[k] for r in held.values()})
        for k in ("qid", "student", "stem", "history")
    }
    assert not any(intersections.values())
    lines(job / "fit.jsonl", population.values())
    lines(job / "dev.jsonl", held.values())
    out = []
    for i, (x, record, t) in enumerate(
        zip(fit, rows(J / "result/rollouts.jsonl"), rows(p), strict=True), 1
    ):
        assert x["id"] == t["id"] == record["id"]
        conditions = population[x["id"]]
        events = ref_rows(x, raw, conditions)
        refs = locate_refs(x, record, events)
        old = sorted({r["qid"] for r in refs if r["category"] != "current"})
        outside = sorted(set(old) - set(x["visible"]))
        before = sorted({r["qid"] for r in refs if r["category"] == "outside_earlier"})
        equal = sorted({r["qid"] for r in refs if r["category"] == "outside_tie"})
        missing = sorted({r["qid"] for r in refs if r["category"] == "missing"})
        assert sorted(before + equal + missing) == outside
        # Independent legacy parser uses a different split rule and checks all events too.
        cross = labels(x, evidence(x, raw[x["id"]]), x["content"])
        assert cross["n"] == len(old) and cross["outside"] == outside
        assert (
            cross["absent"] == sorted(equal + missing)
            and cross["recoverable"] == before
        )
        group = (
            "missing"
            if missing
            else "mixed"
            if before and equal
            else "all_earlier"
            if before
            else "all_tie"
            if equal
            else "none"
        )
        pub = x["public"][1]["content"]
        full = x["teacher"][1]["content"]
        assert full.startswith(pub) and "请按给定学情" in full
        demo = full[len(pub) :].split("请按给定学情", 1)[0]
        demo_old = sorted(set(CITATION.findall(demo)) - {qid(x)})
        out.append(
            {
                "ordinal": i,
                "id": x["id"],
                "current": qid(x),
                "cutoff": conditions["when"],
                "visible": x["visible"],
                "good": x["good"],
                "selected": t["rank"]["near"],
                "ce_old": old,
                "outside": outside,
                "before": before,
                "equal": equal,
                "missing": missing,
                "outside_group": group,
                "refs": refs,
                "demo_old": demo_old,
            }
        )
    assert len(out) == 128 and len(held) == 140
    summary = summarize_refs(out)
    summary.update(
        fit_dev_overlap=intersections,
        fit_history=summarize_population(population),
        dev_history=summarize_population(held),
        panel=sha(p),
        archived={f.as_posix(): sha(f) for f in originals},
    )
    lines(job / "references.jsonl", out)
    dump(job / "summary.json", summary)
    dump(
        job / "verified.json",
        {
            "people": 128,
            "api": 0,
            "new_steps": 0,
            "files": {
                f.name: sha(f) for f in job.iterdir() if f.name != "status.jsonl"
            },
        },
    )
    log(job, "done")
    print(summary)


if __name__ == "__main__":
    run(stage(sys.argv[1]))
