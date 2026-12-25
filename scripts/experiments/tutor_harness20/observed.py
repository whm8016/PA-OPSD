"""Local supplement. Read the probability of a premarked step in the real student draft."""

import datetime
import math
import shutil
import sys
from collections import Counter
from statistics import mean

from ..opd_evolution_research.score import paired
from . import ARMS, DK, ROOT, SRC, dump, lines, read, rows, sha
from .__main__ import log, stage
from .design import tokenizer

FOCUS = (
    ("math", "neutral"),
    ("math", "joint"),
    ("select", "other"),
    ("select", "joint"),
    ("joint", "public"),
)
ROLE = {"wrong": -1, "right": 1, "image": 0, "none": 0}
STRICT = frozenset({"op", "value", "pred"})


def locate(seq, text, example):
    """Find the smallest complete original token interval covering the chosen character."""
    left, right = example.split("~")
    target = left + right
    assert right and text.count(target) == 1, (example, text)
    idx = text.index(target) + len(left)
    tok = tokenizer()
    views = [tok.decode(seq[:i], skip_special_tokens=True) for i in range(len(seq) + 1)]
    assert views[-1] == text
    start = max(i for i, p in enumerate(views) if len(p) <= idx and text.startswith(p))
    end = min(i for i, p in enumerate(views) if len(p) > idx and text.startswith(p))
    assert start < end and all("�" not in t for t in (views[start], views[end]))
    trace = views[end][len(views[start]) :]
    assert right[0] in trace
    return {
        "phrase": target,
        "char": right[0],
        "offset": idx,
        "begin": start,
        "end": end,
        "piece": trace,
        "ids": seq[start:end],
        "prefix_last": views[start][-34:],
    }


def freeze(job):
    job.mkdir(parents=True, exist_ok=False)
    log(job, "freeze_start")
    for name in ("observed.psv", "observed.py"):
        shutil.copyfile(SRC / name, job / name)
    p = ROOT / "probe_smoke01/panel.jsonl"
    assert sha(p) == read(p.parent / "prepared.json")["panel"]
    panel = rows(p)
    f = DK / "draft01/result/draft.jsonl"
    raw = rows(f)
    data = (job / "observed.psv").read_text("utf8").splitlines()
    assert len(data) == len(raw) == len(panel) == 128
    info = []
    for j, (line, x, z) in enumerate(zip(data, panel, raw, strict=True)):
        ix, q, label, kind, pattern, note = line.split("|")
        assert (
            int(ix) == j
            and q == x["current"]
            and x["id"] == z["id"]
            and x["trajectory"] == z["tokens"]
        )
        assert (label == "none") == (not bool(pattern)) and label in ROLE
        anchor = locate(z["tokens"], z["content"], pattern) if pattern else {}
        info.append(
            {
                "index": j,
                "id": x["id"],
                "q": q,
                "cluster": x["cluster"],
                "label": label,
                "kind": kind,
                "image": x["image"],
                "evidence": note,
                "anchor": anchor,
                "strict": bool(ROLE[label]) and kind in STRICT,
            }
        )
    lines(job / "labels.jsonl", info)
    cfg = {
        "stamp": datetime.datetime.now().astimezone().isoformat(),
        "examiner": "Codex harness, one unblinded source reviewer; no model contrasts seen",
        "labels": sha(job / "labels.jsonl"),
        "decisions": sha(job / "observed.psv"),
        "source": sha(job / "observed.py"),
        "drafts": sha(f),
        "panel": sha(p),
        "assignments": dict(Counter(x["label"] for x in info)),
        "strict": dict(Counter(x["label"] for x in info if x["strict"])),
        "n": len(info),
        "split_pieces": sum(len(x["anchor"].get("ids", [])) > 1 for x in info),
        "contrasts": [list(c) for c in FOCUS],
        "main": "Signed change in probability for selected generated token sequence. Missing and image-only claims zero on full panel.",
        "rule": "One local judgment per draft. Prefer a verifiable error when available, otherwise a verifiable correct step. Uncertain image values separate. No assertion about whole-response correctness.",
        "strict_rule": "Only operators, predicates and numbers. Role, first full-stop and image values omitted.",
        "additional": "Signed log probability change, raw score and count directions, equal person and question, cluster bootstrap 5000 seed42.",
        "timing": "Drafts inspected to make labels. This supplement was not part of the original probe design.",
        "results_present": sorted(
            p.parent.name for p in ROOT.glob("probe*/verified.json")
        ),
        "api": 0,
        "updates": 0,
    }
    dump(job / "frozen.json", cfg)
    log(job, "locked", sha=sha(job / "frozen.json"))
    print(cfg)


def assess(rows0, left, right):
    ds = []
    for r in rows0:
        sign = ROLE[r["label"]]
        v, w = r["observed"][left], r["observed"][right]
        ds.append(
            {
                "q": r["q"],
                "cluster": r["cluster"],
                "mass": sign * (v["p"] - w["p"]),
                "log": sign * (v["lp"] - w["lp"]),
                "raw_p": v["p"] - w["p"],
            }
        )
    vals = ("mass", "log", "raw_p")
    s = paired(ds, vals, reps=5000, seed=42)
    s.update(
        person={k: mean(d[k] for d in ds) for k in vals},
        positive=sum(v["mass"] > 0 for v in ds),
        negative=sum(v["mass"] < 0 for v in ds),
        unchanged=sum(v["mass"] == 0 for v in ds),
    )
    return s


def score(job, labels, probe):
    job.mkdir(parents=True, exist_ok=False)
    log(job, "read_start")
    lock = read(labels / "frozen.json")
    assert lock["labels"] == sha(labels / "labels.jsonl") and lock["source"] == sha(
        SRC / "observed.py"
    )
    assert lock["panel"] == sha(probe / "panel.jsonl")
    key = read(probe / "verified.json")
    assert (
        key["kind"] == "probe"
        and key["n"] == 128
        and not key["smoke"]
        and key["steps"] == 0
    )
    score = probe / "result/scores.jsonl"
    assert sha(score) == key["sha"]
    pairs = rows(score)
    assert len(pairs) == 128 * len(ARMS)
    out = []
    for j, x in enumerate(rows(labels / "labels.jsonl")):
        v = x["anchor"]
        terms = {}
        for i, a in enumerate(ARMS):
            case = pairs[j * len(ARMS) + i]
            assert case["id"] == x["id"] and case["arm"] == a
            if v:
                indices = slice(v["begin"], v["end"])
                assert case["trajectory"][indices] == v["ids"]
                lp = sum(case["sampled_logp"][indices])
                terms[a] = {"lp": lp, "p": math.exp(lp)}
            else:
                terms[a] = {"lp": 0.0, "p": 0.0}
        out.append(dict(x, observed=terms))
    assert len(out) == 128
    groups = {
        "all": out,
        "marked": [v for v in out if ROLE[v["label"]]],
        "right": [v for v in out if v["label"] == "right"],
        "wrong": [v for v in out if v["label"] == "wrong"],
        "strict": [v for v in out if v["strict"]],
        "strict_wrong": [v for v in out if v["strict"] and v["label"] == "wrong"],
        "text_only": [v for v in out if ROLE[v["label"]] and not v["image"]],
    }
    result = {
        a + "_minus_" + b: {n: assess(g, a, b) for n, g in groups.items()}
        for a, b in FOCUS
    }
    lines(job / "rows.jsonl", out)
    dump(job / "results.json", result)
    shutil.copyfile(SRC / "observed.py", job / "observed.py")
    dump(
        job / "verified.json",
        {
            "scores": key["sha"],
            "freeze": sha(labels / "frozen.json"),
            "n": 128,
            "api": 0,
            "updates": 0,
            "rows": sha(job / "rows.jsonl"),
            "results": sha(job / "results.json"),
        },
    )
    log(job, "done")
    for k, v in result.items():
        print(
            k,
            [
                (
                    name,
                    s["rows"],
                    round(s["mean"]["mass"], 4),
                    [round(a, 4) for a in s["ci95"]["mass"]],
                )
                for name, s in v.items()
            ],
        )


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(stage(sys.argv[2]))
    elif sys.argv[1] == "score":
        score(*(stage(x) for x in sys.argv[2:]))
    else:
        raise ValueError("Choose freeze or score")
