"""Replay archived model completions through the pinned upstream parser, offline only."""

import shutil, sys, traceback
from collections import defaultdict, Counter
from types import SimpleNamespace
from .build import ROOT, official, sha, rows, save, load
from .score import unique


def replay(out, source):
    e = official()
    d = ROOT / source
    manifest = load(d / "returned.json")
    assert manifest["exit"] == 0 and sha(d / "return.tar") == manifest["archive"]
    assert all(sha(d / f) == v for f, v in manifest["files"].items())
    p = d / "payload"
    packet = load(p / "config.json")
    assert all(sha(p / f) == v for f, v in packet["files"].items())
    queries = unique(p / "queries.jsonl")
    pred = unique(d / "result/pred.jsonl")
    history = unique(p / "inputs.jsonl")
    assert set(queries) == set(pred) == set(history) == set(packet["ids"])
    raw = defaultdict(list)
    for v in rows(d / "result/raw.jsonl"):
        raw[v["key"]].append(v["text"])
    assert set(raw) == set(pred)
    counts = Counter()
    details = []
    for k, v in pred.items():
        it = iter(raw[k])
        consumed = []

        def mock(**kw):
            assert (
                kw["temperature"] == 0
                and kw["max_completion_tokens"] == 3000
                and kw["messages"]
                == e.build_messages(*e._build_prompts(history[k], queries[k]))
            )
            t = next(it)
            consumed.append(t)
            return t

        e.chat_completion_with_retry = mock
        try:
            row = e.process_one_sample(
                SimpleNamespace(
                    temperature=0,
                    max_completion_tokens=3000,
                    model="student",
                    debug=False,
                ),
                history[k],
                queries[k],
            )
        except (RuntimeError, UnboundLocalError) as ex:
            assert (
                len(consumed) == 5
                and v["reason"].startswith("ERROR: " + type(ex).__name__)
                and v["diagnosis"] == ""
                and v["content"] == ""
            )
            counts["empty"] += 1
        else:
            assert row == v
            counts["valid"] += 1
        assert consumed == raw[k]
        counts["calls"] += len(consumed)
        counts["repeated"] += len(consumed) > 1
        details.append(
            dict(
                key=k,
                calls=len(consumed),
                distinct=len(set(consumed)),
                label=v["diagnosis"],
                chars=[len(t) for t in consumed],
            )
        )
    save(out / "details.json", details)
    save(out / "verified.json", counts)
    print(counts)


if __name__ == "__main__":
    out = ROOT / sys.argv[1]
    out.mkdir()
    shutil.copy(__file__, out)
    try:
        replay(out, sys.argv[2])
    except Exception:
        (out / "failed.txt").write_text(traceback.format_exc(), "utf8")
        raise
