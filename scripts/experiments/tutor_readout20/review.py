"""Question-level, source-hidden review deck and paired, cluster-aware summaries."""

import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import OUT, PINS, PLAN, dump, lines, read, rows, sha, witness
from .audit import bind_hash
from .history import KEYS


def use(stage, filename):
    assert re.fullmatch("[a-z][a-z0-9_]+", stage)
    d = OUT / stage
    receipt = read(d / "status.json")
    assert receipt["status"] == "done" and receipt["files"][filename] == sha(
        d / filename
    )
    assert read(d / "config.json")["plan"] == sha(PLAN)
    return d / filename


def reviewed(stages):
    known = {}
    if stages != "-":
        for name in stages.split(","):
            for lab in rows(use(name, "labels.jsonl")):
                k = lab["key"]
                assert k not in known or known[k] == lab
                known[k] = lab
    return known


def collect(stages):
    bags = {}
    for stage in stages.split(","):
        assert read(use(stage, "summary.json"))["mode"] == "full"
        by = defaultdict(list)
        for s in rows(use(stage, "samples.jsonl")):
            assert bind_hash(s["q"], s["content"]) == s["key"]
            by[s["group"]].append(s)
        assert not by.keys() & bags.keys()
        bags.update(by)
    base = next(iter(bags.values()))
    assert len(base) == 140
    for records in bags.values():
        assert len(records) == 140 and sum(s["text_only"] for s in records) == 86
        for x, y in zip(base, records, strict=True):
            assert all(
                x[k] == y[k]
                for k in (
                    "i",
                    "id",
                    "q",
                    "question",
                    "text_only",
                    "predicted",
                    "card_facts",
                    "n_prior",
                    "n_same",
                )
            )
    return bags


def deck(out, stages, prior="-"):
    """The deck includes no group, prompt, score, learner or answer-source fields."""
    known = reviewed(prior)
    bags = collect(stages)
    assert sha(Path(witness.__file__)) == PINS[Path(witness.__file__)]
    check = witness.verify()
    same = {}
    for part in bags.values():
        for x in part:
            if x["text_only"]:
                key = x["key"]
                rec = {
                    "q": x["q"],
                    "statement": x["question"],
                    "answer": x["content"],
                    "calculation": check[x["q"]],
                }
                assert key not in same or rec == same[key]
                same[key] = rec
    todo = [k for k in sorted(same) if k not in known]
    # Keep same-question alternatives together while shuffling both task and arm order.
    rng = random.Random(20261220)
    rng.shuffle(todo)
    q_order = sorted({same[k]["q"] for k in todo})
    rng.shuffle(q_order)
    todo.sort(key=lambda k: q_order.index(same[k]["q"]))
    blind = [dict(j=i, **same[k]) for i, k in enumerate(todo, 1)]
    lines(out / "deck.jsonl", blind)
    dump(
        out / "manifest.json",
        {
            "stages": stages,
            "prior": prior,
            "unique": len(same),
            "reused": len(same) - len(todo),
            "pending": len(todo),
            "n_text": sum(
                len([s for s in part if s["text_only"]]) for part in bags.values()
            ),
            "seed": 20261220,
            "sha": sha(out / "deck.jsonl"),
        },
    )
    print("unique/reused/pending", len(same), len(same) - len(todo), len(todo))


def rate(out, board, label):
    manifest = read(use(board, "manifest.json"))
    source = use(board, "deck.jsonl")
    assert manifest["sha"] == sha(source)
    blind = rows(source)
    name = Path(label)
    assert name.name == label and label.endswith(".tsv")
    shutil.copyfile(OUT / label, out / "review.tsv")
    data = (out / "review.tsv").read_text("utf8").splitlines()
    assert data[0] == "# " + manifest["sha"]
    answers = []
    for i, (s, row) in enumerate(zip(blind, data[1:], strict=True), 1):
        j, code, quote, why = row.split("\t")
        assert i == s["j"] == int(j) and len(why) >= 4, (j, "index or short reason")
        assert re.fullmatch("[EPDU][ncfw]", code), code
        main, sub = code
        # c = fully correct disclosure, f = one part, w = wrong disclosure.
        assert (sub != "c" or main in "ED") and (main != "D" or sub == "c")
        assert sub != "w" or main == "E"
        assert (quote == "<空>" and not s["answer"].strip() and code == "Un") or (
            quote and quote in s["answer"]
        ), (j, quote, s["answer"])
        k = bind_hash(s["q"], s["answer"])
        answers.append(
            {
                "key": k,
                "q": s["q"],
                "main": main,
                "disclosure": sub,
                "excerpt": quote,
                "reason": why,
            }
        )
    assert len(answers) == len({v["key"] for v in answers}) == manifest["pending"]
    assert not {v["key"] for v in answers} & reviewed(manifest["prior"]).keys()
    lines(out / "labels.jsonl", answers)
    counts = Counter(a["main"] for a in answers)
    dump(
        out / "summary.json",
        {
            "source": manifest["sha"],
            "labels": sha(out / "review.tsv"),
            "unique": len(answers),
            "judgments": counts,
            "reviewer": "Codex single reviewer",
            "api": 0,
        },
    )
    print("unique text labels", len(answers), counts)


def contrast(before, after, attr):
    """Per-person average of paired differences, sampled by whole question."""
    assert len(before) == len(after) > 0
    qs = sorted({s["q"] for s in before})
    pos = {q: i for i, q in enumerate(qs)}
    keys = np.array([pos[s["q"]] for s in before])
    b = np.array([int(s["metric"][attr]) for s in before])
    a = np.array([int(s["metric"][attr]) for s in after])
    d = a - b
    n = np.bincount(keys)
    totals = np.bincount(keys, weights=d)
    rng = np.random.default_rng(42)
    samples = rng.integers(0, len(qs), size=(20000, len(qs)))
    diff = totals[samples].sum(1) / n[samples].sum(1)
    jk = (d.sum() - totals) / (len(d) - n) if len(qs) > 1 else None
    return {
        "n": len(b),
        "questions": len(qs),
        "before": int(b.sum()),
        "after": int(a.sum()),
        "up": int((d > 0).sum()),
        "same": int((d == 0).sum()),
        "down": int((d < 0).sum()),
        "mean": float(d.mean()),
        "ci": np.quantile(diff, [0.025, 0.975]).tolist(),
        "qmean": float(np.mean(totals / n)),
        "omit_one": [float(jk.min()), float(jk.max())] if jk is not None else None,
    }


def compare(out, stages, ratings, *contrasts):
    bags = collect(stages)
    known = reviewed(ratings)
    assigned = ratings != "-"
    summary = {
        "groups": {},
        "contrasts": {},
        "seed": 42,
        "draws": 20000,
        "api": 0,
        "formal_content": False,
        "rated": assigned,
    }
    math_keys = ["E", "D", "U", "P", "full", "part", "wrong_answer", "disclosed"]
    export = []
    for g, part in bags.items():
        for s in part:
            s["metric"] = dict(s["flags"], no_eos=not s["stopped"])
            s["math"] = None
            if assigned and s["text_only"]:
                lab = known[s["key"]]
                assert lab["q"] == s["q"]
                s["math"] = lab
                s["metric"].update({k: lab["main"] == k for k in "EDUP"})
                s["metric"].update(
                    full=lab["disclosure"] == "c",
                    part=lab["disclosure"] == "f",
                    wrong_answer=lab["disclosure"] == "w",
                    disclosed=lab["disclosure"] != "n",
                )
            export.append(s)

        def acc(k, records=part):
            return sum(x["metric"].get(k, False) for x in records)

        summary["groups"][g] = {
            "n": len(part),
            "flags": {k: acc(k) for k in (*KEYS, "no_eos")},
            "math": {k: acc(k) for k in math_keys} if assigned else None,
            "math_n": sum(x["math"] is not None for x in part),
            "no_image_access": sum(not x["text_only"] for x in part),
        }
        if assigned:
            assert sum(acc(k) for k in "EDUP") == 86
    for pair in contrasts:
        after, before = pair.split("-")
        a, b = bags[after], bags[before]
        same = [x["content"] == y["content"] for x, y in zip(b, a, strict=True)]
        change = {k: contrast(b, a, k) for k in (*KEYS, "no_eos")}
        share = [(x, y) for x, y in zip(b, a, strict=True) if x["text_only"]]
        math = {}
        if assigned:
            left, right = map(list, zip(*share, strict=True))
            math = {k: contrast(left, right, k) for k in math_keys}
        summary["contrasts"][pair] = {
            "same_text": sum(same),
            "flags": change,
            "math": math,
            "math_flips": dict(
                Counter(x["math"]["main"] + y["math"]["main"] for x, y in share)
            )
            if assigned
            else None,
        }
    lines(out / "paired.jsonl", export)
    dump(out / "summary.json", summary)
    print(
        {
            g: (x["n"], x["math"], x["flags"]["outside"])
            for g, x in summary["groups"].items()
        }
    )
