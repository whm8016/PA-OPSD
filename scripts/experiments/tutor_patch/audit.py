"""Independently reconstruct grade means, first-error selections and repeated artifacts."""

import json, sys, re
from pathlib import Path
from statistics import mean
from collections import Counter
from .prepare import H, LAB, G, rows, dump, write, digest, load, code
from ..tutor_handoff.pack import LAB as OLD, salt
from ..tutor_handoff.model import read_tags
from ..tutor_handoff.learn import SEEDS
from ..tutor_handoff.evaluate import interval


def run(out):
    out.mkdir()
    root = out.parent
    match = {}
    for a, b in [
        ("stable01", "stable02"),
        ("cfit01", "cfit02"),
        ("grade01", "grade02"),
        ("transfer01", "transfer02"),
    ]:
        for f in sorted((root / a).rglob("*.json*")):
            if f.name == "lock.json":
                continue
            assert digest(f) == digest(root / b / f.relative_to(root / a)), f
            match[str(f.relative_to(root))] = digest(f)
    dump(out / "repeat.json", match)
    for f in [root / f"{p}/lock.json" for p in ("stable01", "cfit01", "grade01")]:
        for name, h in load(f).items():
            assert digest(Path(name)) == h
    cases = rows(root / "prep01/plan.jsonl")
    texts = {x["hash"]: x["content"] for x in rows(root / "prep01/texts.jsonl")}
    outputs = {
        x["hash"]: x
        for f in sorted((root / "content").glob("*/calls.jsonl"))
        for x in rows(f)
    }
    assert (
        len(outputs) == 114 and len({o["response_id"] for o in outputs.values()}) == 114
    )
    assert set(outputs) == set(texts)
    assert len(list((root / "content/slots").glob("*.json"))) == 114
    graded = {x["hash"]: x for x in rows(root / "grade01/audited.jsonl")}
    archived = rows(root / "grade01/paired.jsonl")
    refs = rows(G / "generate/responses.jsonl")
    fix = {v[0]: v[4:] for v in load(LAB / "changes.json")}
    diffs = []
    for p, a in zip(cases, archived, strict=True):
        i = p["i"]
        src = refs[i - 1]
        assert i == a["i"]
        for j, k in enumerate(["original", "fix", "wording"]):
            s = src["content"]
            for pair in fix[i]:
                s = s.replace(pair[0], pair[j])
            h = p["actions"][k]
            assert (
                texts[h] == s
                and code(src["id"], s) == h
                and outputs[h]["id"] == src["id"]
            )
            raw = json.loads(
                outputs[h]["raw"]
                .strip()
                .removeprefix("""```json""")
                .removesuffix("""```""")
            )
            keys = [
                "history_score",
                "strategy_score",
                "coherence_score",
                "comprehension_score",
            ]
            assert {k: int(raw[k]) for k in keys + ["overall_score"]} == graded[h][
                "score"
            ]
            assert mean(int(raw[d]) for d in keys) == a["scores"][k]["avg"]
        h = src["content"]
        cue = max(
            [
                v.end()
                for v in re.finditer(
                    r"\[\d+\]|以前|之前做|上次|那道题|那道|刚才|做过|学过|表现|掌握|还记得|原来做|回忆|之前那样",
                    h,
                )
            ]
            + [0]
        )
        scores = a["scores"]
        diffs.append(
            dict(
                i=i,
                q=p["q"],
                prefix_clean=cue <= p["spans"][0]["l"],
                delta=scores["fix"]["avg"] - scores["wording"]["avg"],
                hist=scores["fix"]["history_score"]
                - scores["wording"]["history_score"],
                residual=scores["original"]["avg"] - scores["old_full"]["avg"],
                hist0=scores["original"]["history_score"]
                - scores["old_full"]["history_score"],
                best=scores["fix"]["avg"]
                > max(scores[k]["avg"] for k in ("old_full", "original", "wording")),
            )
        )
    assert len(diffs) == 38
    assert (
        mean(x["delta"] for x in diffs)
        == load(root / "grade01/results.json")["comp"]["fix-wording"]["avg"]["paired"][
            "mean"
        ]
    )
    write(out / "changes.jsonl", diffs)
    info = {}
    for name, rs in [
        ("all", diffs),
        ("clean", [v for v in diffs if v["prefix_clean"]]),
    ]:
        info[name] = {}
        for k in ["delta", "hist", "residual", "hist0"]:
            ds = [x[k] for x in rs]
            info[name][k] = dict(
                **interval([x["q"] for x in rs], ds),
                win=sum(x > 0 for x in ds),
                tie=ds.count(0),
                loss=sum(x < 0 for x in ds),
                mad=mean(map(abs, ds)),
            )
    # Recheck negative pool, re-keying and first-round draws independently.
    tr = read_tags(H / "pack02", "train")
    assert len(tr) == 79
    chk = []
    for seed in SEEDS:
        folder = root / "stable01" / str(seed)
        logs = [load(folder / (k + ".json")) for k in ("live", "fixed")]
        assert logs[0]["events"][:2] == logs[1]["events"][:2]
        first = load(root / "fit01" / str(seed) / "live.json")["events"][0]["selected"]
        assert [v for i, v in enumerate(first) if i not in [8, 63]] == logs[0][
            "events"
        ][0]["selected"]
        for model in logs:
            trace = []
            for j, r in enumerate([x for i, x in enumerate(tr) if i not in [8, 63]]):
                vs = [e["selected"][j] for e in model["events"]]
                assert all(
                    b < r["e"] if r["e"] else 1 <= b <= len(r["ends"]) for b in vs
                )
                n = r["e"] or len(r["ends"])
                assert len(set(vs[: min(3, n)])) == min(3, n)
            chk.append(
                dict(seed=seed, steps=[t["loss"]["steps"] for t in model["events"]])
            )
    dump(
        out / "check.json",
        dict(
            files=len(match),
            independent=info,
            strict=sum(x["best"] for x in diffs),
            training=chk,
        ),
    )
    print(len(match), info["clean"]["hist"], sum(x["best"] for x in diffs))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
