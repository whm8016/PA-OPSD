"""Hide sources, choices and scores. Full draft is preserved for review."""

from collections import Counter, defaultdict
from pathlib import Path
import random, sys
from tokenizers import Tokenizer
from .roles import roles, possible
from .extract import ROOT, PACK, EXTERNAL, sha, stem, identity, load, read, dump, write

DIRS = [
    "citation_prefix_20261216_r2/teacher",
    "next_step_20261216_r1/math",
    "grounded_opd_bupt_20261215_r1/route",
    *[
        "grounded_replication_20261216_r1/" + k
        for k in ("joint2718", "nodemo42", "sft2718")
    ],
    "grounded_replication_20261216_r2/fixed42",
    *[
        "order_consistency_20261216_r1/" + k + str(seed)
        for seed in [314, 2718]
        for k in ["joint", "sft", "paired", "consistent"]
    ],
]


def run(out):
    out.mkdir()
    root = out.parent
    vocab = Tokenizer.from_file(
        ".codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json"
    )
    for p, v in load(root / "induce01/lock.json").items():
        assert sha(Path(p)) == v
    cards = load(root / "induce01/rules.json")
    pub = read(PACK / "public.jsonl")
    base = read(ROOT / "grounded_opd_bupt_20261215_r1/uniform/generate/responses.jsonl")
    prev = {
        (row["id"], t)
        for tag in ["main", "six", "four"]
        for row in read(EXTERNAL / (tag + ".jsonl"))
        for t in row["text"]
    }
    keep = defaultdict(list)
    sources = {}
    for arm in DIRS:
        d = ROOT / arm / "generate"
        cfg = load(d / "config.json")
        assert (
            cfg["base_revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
            and cfg["max_new_tokens"] == 192
        )
        assert cfg["greedy"] and cfg["batch_size"] == 4
        f = d / "responses.jsonl"
        rows = read(f)
        assert len(rows) == 140
        for i, (v, r, a) in enumerate(zip(pub, rows, base, strict=True)):
            assert (
                v["id"] == r["id"] == a["id"]
                and r["prompt"] == a["prompt"]
                and r["prediction"] == a["prediction"]
            )
            assert len(r["tokens"]) <= 192 and r["content"] == vocab.decode(
                r["tokens"], skip_special_tokens=True
            )
            keep[i, r["content"]].append(arm)
        sources[arm] = dict(raw=sha(f), config=sha(d / "config.json"))
    data = []
    elig = {}
    excluded = 0
    for i, v in enumerate(pub):
        s = stem(v)
        elig[i] = (
            []
            if "image_" in s or "如图" in s or "下图" in s
            else possible(roles(s), cards["role"])
        )
    for (i, t), arms in keep.items():
        v = pub[i]
        if (v["id"], t) in prev:
            excluded += 1
            continue
        data.append(
            dict(
                i=i,
                q=identity(v["public"])[0],
                t=t,
                eligible=bool(elig[i]),
                sources=arms,
            )
        )
    random.Random(1216).shuffle(data)
    for n, r in enumerate(data):
        r["code"] = n + 1
    write(out / "lookup.jsonl", data)
    panel = [{k: v[k] for k in ["q", "t", "code"]} for v in data if v["eligible"]]
    write(out / "review.jsonl", panel)
    summary = dict(
        n=len(DIRS) * 140,
        unique=len(keep),
        exclude=excluded,
        remaining=len(data),
        eligible=len(panel),
        distribution=Counter(x["q"] for x in panel),
        sources=sources,
        review=sha(out / "review.jsonl"),
        lookup=sha(out / "lookup.jsonl"),
    )
    dump(out / "summary.json", summary)
    print({k: v for k, v in summary.items() if k != "sources"})


if __name__ == "__main__":
    run(Path(sys.argv[1]))
