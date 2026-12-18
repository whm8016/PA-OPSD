"""Independent reconstruction from displayed numbers, plus real-identifier deployment replay."""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ..lesson_rank.pack import ALIGN, OLD, fields, load, read, sha, write
from .prepare import TOK


def first(text):
    m = re.search(r"\[([0-9]+)\]", text)
    return m[1] if m else None


def score(rec, ref):
    if ref == rec[0]:
        return 1
    if ref == rec[1]:
        return -1
    return 0


def signflip(terms):
    # Coefficients of product of (1+x^(2*abs(k))) encode all signs.
    dist = np.array([1], dtype=object)
    for k in terms:
        poly = np.zeros(1 + 2 * abs(k), dtype=object)
        poly[0] = 1
        poly[-1] += 1
        dist = np.convolve(dist, poly)
    assert sum(dist) == 2 ** len(terms)
    threshold = abs(sum(terms))
    return sum(
        v for j, v in enumerate(dist) if abs(j - len(dist) // 2) >= threshold
    ) / sum(dist)


def timing(g, w):
    if g == w:
        return "identical"
    idx = next(i for i, (x, y) in enumerate(zip_longest(g, w)) if x != y)
    left, right = [re.search(r"\[[0-9]+\]", t) for t in [g, w]]
    if (
        left
        and right
        and left.start() < idx < left.end()
        and right.start() < idx < right.end()
    ):
        return "in_number"
    return "elsewhere"


def run(root, out):
    assert __debug__
    out.mkdir()
    status = load(root / "full/verified.json")
    pkt = load(root / "packet.json")
    for k, v in pkt["local"].items():
        assert sha(root / k) == v
    assert (
        sha(TOK) == pkt["tokenizer"]
        and sha(root / "packet/inputs.jsonl") == pkt["files"]["inputs.jsonl"]
    )
    tok = Tokenizer.from_file(str(TOK))
    inputs = read(root / "packet/inputs.jsonl")
    prompts = read(root / "messages.jsonl")
    key = read(root / "key.jsonl")
    raw = root / "full/responses.jsonl"
    stats = load(root / "stats01/summary.json")["all"]
    assert sha(raw) == status["hash"]
    paths = [
        OLD / "uniform/generate/responses.jsonl",
        ALIGN / "uniform_full/responses.jsonl",
    ]
    ids = load(OLD / "uniform/verified.json")
    rev = load(ALIGN / "uniform_full/ok.json")
    assert (
        ids["adapter"]
        == rev["binding"]["adapter"]
        == status["binding"]["config"]["arm"]["adapter"]
    )
    assert (
        sha(paths[0]) == ids["sha256"] == rev["binding"]["cache"]
        and sha(paths[1]) == rev["sha"]
    )
    archives = [{v["id"]: v for v in read(f)} for f in paths]
    groups = defaultdict(list)
    people = []
    for info, vec, texts, line in zip(key, inputs, prompts, read(raw), strict=True):
        q = info["qid"]
        assert texts["id"] == info["id"]
        replies = dict(zip(info["order"], line["answers"], strict=True))
        answers = {k: first(x["text"]) for k, x in replies.items()}
        pair = [info["success"], info["wrong"]]
        marks = [info["map"][k] for k in pair]
        assert [int(info["current"][v]) - 1 for v in "GW"] == list(map(int, marks))
        assert int(info["current"]["N"]) * 2 == sum(map(int, marks))
        for k, msg in texts["prompts"].items():
            start, card, _ = fields(msg)
            assert start.splitlines()[1] == f"[{info['current'][k]}]"
            lines = card["可引用历史"]
            a, b = info["positions"]
            if info["reverse"]:
                a, b = b, a
            for h, t, tag in zip(
                [a, b], pair if k == "R" else marks, ["正确", "错误"], strict=True
            ):
                assert lines[h].startswith(f"[{t}]\n") and lines[h].endswith(
                    "结果: " + tag
                )
        target = {k: score(pair if k == "R" else marks, z) for k, z in answers.items()}
        old = archives[int(info["reverse"])][info["id"]]
        prompt = vec["ids"][info["order"].index("R")]
        replay = None
        if prompt == old["prompt"]:
            t = tok.decode(old["tokens"][:64], skip_special_tokens=True)
            ref = first(t)
            replay = {
                "nf4": ref,
                "same": ref == answers["R"],
                "target": score(pair, ref),
                "both_empty": not ref and not answers["R"],
            }
        dt = target["G"] - target["W"]
        timing_label = timing(replies["G"]["text"], replies["W"]["text"])
        for name in [
            "all",
            "original" if not info["reverse"] else "swapped",
            "no_image" if info["no_image"] else "with_image",
            "good_lower" if info["low"] else "good_higher",
        ]:
            groups[name].append((q, dt))
        people.append(
            {
                "id": info["id"],
                "qid": q,
                "reverse": info["reverse"],
                "refs": answers,
                "values": target,
                "timing": timing_label,
                "delta": dt / 2,
                "replay": replay,
            }
        )
    assert len(people) == 110
    summary = {}
    for name, items in groups.items():
        qids = sorted({q for q, d in items})
        terms = [sum(d for q, d in items if q == s) for s in qids]
        n = [sum(q == s for q, _ in items) for s in qids]
        rng = np.random.default_rng(42)
        w = rng.multinomial(len(n), [1 / len(n)] * len(n), size=10000)
        vals = (w @ terms) / (2 * (w @ n))
        ci = np.percentile(vals, [2.5, 97.5])
        p = signflip(terms)
        primary = load(root / "stats01/summary.json")[name]["primary"]
        assert np.allclose(primary["ci"], ci) and math.isclose(primary["p"], p)
        assert math.isclose(primary["mean"], sum(terms) / len(items) / 2)
        summary[name] = {
            "n": len(items),
            "mean": primary["mean"],
            "ci": ci.tolist(),
            "p": p,
        }
    assert stats["n"] == len(people)
    summary["replay"] = {}
    for reverse in [False, True, None]:
        subset = [r for r in people if reverse is None or r["reverse"] == reverse]
        valid = [r for r in subset if r["replay"]]
        summary["replay"][str(reverse)] = {
            "total": len(subset),
            "n": len(valid),
            "same": sum(r["replay"]["same"] for r in valid),
            "both_empty": sum(r["replay"]["both_empty"] for r in valid),
            "bf16": dict(Counter(r["values"]["R"] for r in valid)),
            "nf4": dict(Counter(r["replay"]["target"] for r in valid)),
        }
    summary["first_difference"] = dict(Counter(r["timing"] for r in people))
    summary["different_brackets"] = dict(
        Counter(r["timing"] for r in people if r["refs"]["G"] != r["refs"]["W"])
    )
    summary["nonzero"] = dict(Counter(r["timing"] for r in people if r["delta"] != 0))
    summary["hashes"] = {
        str(f): sha(f) for f in [raw, *paths, Path(__file__), root / "补充核验.md"]
    }
    write(out / "review.jsonl", people)
    (out / "audit.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), "utf8"
    )
    print(summary["replay"], summary["first_difference"], summary["nonzero"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:3]))
