"""Rebuild model-visible tokens from the original user turns and lane 1, without references."""

import sys, shutil, traceback
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
from .job import ROOT
from .prepare import (
    BASE,
    STATE,
    TOK,
    D,
    M,
    load,
    save,
    line,
    rows,
    sha,
    encoded,
    memory,
    evidence,
)
from ..event_readout.features import unpack


def run(out):
    d = ROOT / "data04"
    samples = load(ROOT / "check01/samples.json")
    panel = set(samples["train"] + samples["test"])
    original = (
        list(rows(BASE / "sft_memory_first.jsonl"))
        + list(rows(BASE / "stage2.jsonl"))
        + list(rows(BASE / "dev_prompts.jsonl"))
    )
    state = {r["sample_id"]: r for r in rows(STATE / "states.jsonl")}
    sys.path.insert(0, str(STATE.resolve()))
    import lookup

    assert Path(lookup.__file__).resolve() == (STATE / "lookup.py").resolve()
    store = lookup.Store(STATE)
    tok = Tokenizer.from_file(str(TOK))
    grouped = {}
    counts = Counter()
    with (out / "checks.jsonl").open("x", encoding="utf8") as f:
        for v, x in zip(
            rows(d / "public.jsonl"), rows(d / "local_only.jsonl"), strict=True
        ):
            i = v["i"]
            if i not in panel:
                continue
            r = original[i]
            assert x["i"] == i and r["sample_id"] == x["id"]
            s = state[r["sample_id"]]
            past, c, qs = unpack(r["messages"][1]["content"])
            public = [
                dict(
                    q=t["qid"],
                    body=t["body"],
                    tags=t["concepts"],
                    time=t["date"].isoformat(),
                    ok=t["ok"],
                )
                for t in past + [c]
            ]
            events = [
                dict(
                    sample_id=s["sample_id"],
                    pos=j + 1,
                    i=i * 199 + j,
                    t=t["time"],
                    q=t["q"],
                    correct=t["ok"],
                )
                for j, t in enumerate(public[:-1])
            ]
            own = store.replay(r["sample_id"], c["qid"], s["cutoff"], events)
            assert s == own
            prompts, slots = evidence(public, own)
            text, order = memory(public, qs, i)
            assert order == x["order"] and slots == x["slots"]
            rebuilt = {k: encoded(tok, D, t) for k, t in prompts.items()}
            rebuilt["memory"] = encoded(tok, M, text)
            assert rebuilt == v["prompts"]
            assert all(t["time"] < public[-1]["time"] for t in slots)
            counts["ties"] += 199 - s["prefix_size"]
            counts["strict"] += s["prefix_size"]
            counts["people"] += 1
            grouped[i] = dict(
                split=x["split"],
                current=x["q"],
                key=x["cluster"],
                previous={e["q"] for e in slots},
                shown={e["q"] for e in public[:-1]},
            )
            line(
                f,
                dict(
                    i=i,
                    split=x["split"],
                    strict=s["prefix_size"],
                    n=len(slots),
                    lengths={k: len(v) for k, v in rebuilt.items()},
                ),
            )
    assert len(grouped) == 96 and counts["ties"] + counts["strict"] == 96 * 199
    A = [v for v in grouped.values() if v["split"] == "fit"]
    overlap = {}
    for s in ["hold", "dev"]:
        B = [v for v in grouped.values() if v["split"] == s]
        assert len(A) == 64 and len(B) == 16
        q = {b["current"] for b in B}
        overlap[s] = dict(
            current=len(q & {a["current"] for a in A}),
            clusters=len({a["key"] for a in A} & {b["key"] for b in B}),
            old_candidates=len(q & set.union(*(a["previous"] for a in A))),
            old_records=len(q & set.union(*(a["shown"] for a in A))),
        )
    save(
        out / "verified.json",
        dict(api=0, counts=counts, overlap=overlap, source=sha(d / "public.jsonl")),
    )
    print(counts, overlap)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        run(out)
    except Exception:
        (out / "status").write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), "utf8")
        raise
    (out / "status").write_text("complete")
