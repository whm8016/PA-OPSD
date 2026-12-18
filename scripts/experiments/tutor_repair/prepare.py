"""Validate 420 source students and 140 development students."""

import sys, random, collections
from .task import *
from ..study_cards.classifier_content import unpack


def verify(r, raw):
    assert raw["sample_id"] == r["id"]
    original, hist = unpack(raw)
    cur, card, _ = split(r)
    assert original == cur and len(hist) == 199
    assert all(t in hist for t in card[H])
    assert change(r, card[H]) == r
    facts(r)
    return change(r, sorted(card[H], key=hist.index)), sum(
        date(t) == date(cur) for t in hist
    )


def public(r):
    return {k: r[k] for k in ["id", "public", "prediction"]}


def run(out):
    out.mkdir()
    p = out.parent.parent
    original = p / "gold_evidence_first/inputs_v1"
    old = p / "grounded_opd_bupt_20261215_r1"
    src = old / "panel01/inputs"
    train = rows(src / "sft420.jsonl")
    dev = rows(src / "dev.jsonl")
    prior = rows(old / "uniform/rollouts.jsonl")
    raw = {
        x["sample_id"]: x
        for f in ["sft_legacy", "dev_prompts"]
        for x in rows(original / (f + ".jsonl"))
    }
    new = {
        r["id"]: public(r)
        for r in rows(p / "harness_cross_20261216_r1/panel.jsonl")
        if r["arm"] == "B"
    }
    assert len(raw) == 560 and len(train) == 420 and len(dev) == len(new) == 140
    groups = collections.defaultdict(list)
    stats = collections.Counter()
    meta = {}
    for i, r in enumerate(map(public, train + dev)):
        idx = r["id"]
        c, ties = verify(r, raw[idx])
        now, good, bad = facts(r)
        key = "train" if i < 420 else "dev"
        meta[idx] = dict(
            qid=now,
            ties=ties,
            split=key,
            good=sorted(good),
            bad=sorted(bad),
            change=r != c,
        )
        stats[key, "same clock in full history"] += int(ties > 0)
        stats[key, "changed"] += int(r != c)
        if good and bad:
            stats[key, "mixed"] += 1
            stats[key, "first success"] += q(split(r)[1][H][0]) in good
        if key == "dev":
            b = new[idx]
            verify(b, raw[idx])
            assert b["prediction"] == r["prediction"]
            assert split(b)[0] == split(r)[0] and {**split(b)[1], H: []} == {
                **split(r)[1],
                H: [],
            }
            add(out / "dev.jsonl", dict(A=r, T=c, B=b))
        else:
            z = prior[i]
            assert z["id"] == idx
            s = status(r, z["response"])
            add(out / "archive.jsonl", dict(id=idx, **s, response=z["response"]))
            stats[key, "outside"] += s["outside"]
            stats[key, "wrong and no outside"] += s["wrong"] and not s["outside"]
            if (
                good
                and r != c
                and len({q(t) for t in split(r)[1][H]}) == len(split(r)[1][H])
            ):
                groups[now].append([r, c])
    assert len(meta) == len(set(i.split("||")[0] for i in meta)) == 560
    for f in (lambda x: x["qid"],):
        assert not {f(x) for x in meta.values() if x["split"] == "train"} & {
            f(x) for x in meta.values() if x["split"] == "dev"
        }
    rng = random.Random(1216)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Allocate whole current questions. No student or current question crosses blocks.
    blocks = {}
    for name, n in [
        ("smoke", 8),
        ("check1", 16),
        ("check2", 16),
        ("check3", 16),
        ("learn1", 64),
        ("learn2", 64),
        ("learn3", 64),
    ]:
        items = []
        while len(items) < n:
            items.extend(groups[keys.pop()])
        rng.shuffle(items)
        blocks[name] = items[:n]
        for pair in items[:n]:
            add(out / (name + ".jsonl"), pair)
    config = dict(
        seed=1216,
        stats={str(k): v for k, v in stats.items()},
        blocks={k: [x[0]["id"] for x in vs] for k, vs in blocks.items()},
        files={f.name: digest(f) for f in out.glob("*.jsonl")},
        sources={
            str(f): digest(f)
            for f in [
                src / "sft420.jsonl",
                src / "dev.jsonl",
                old / "uniform/rollouts.jsonl",
                original / "sft_legacy.jsonl",
                original / "dev_prompts.jsonl",
                p / "harness_cross_20261216_r1/panel.jsonl",
            ]
        },
    )
    write(out / "meta.json", meta)
    write(out / "manifest.json", config)
    print(config["stats"], len(keys))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
