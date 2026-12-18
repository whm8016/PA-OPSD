"""Inspect the final student-facing question and the entire retained draft."""

from pathlib import Path
import sys
from collections import Counter
from .ask import read_q, questions, weak, lex, sentence
from .pack import digest, rows, load, dump, write, LAB
from .model import outcome, cut
from .evaluate import interval
from .learn import SEEDS


def score(r, b):
    n = len(r["ends"])
    y = outcome(r, b)
    return dict(
        **y,
        turn=int(b in r["a"]),
        any=int(y["ok"] and any(j <= b for j in r["a"])),
        stop=int(b < n),
        chars=len(cut(r, b)),
        b=b,
    )


def run(out):
    out.mkdir()
    root = out.parent
    pack = root / "pack02"
    for stage in ("qfit01", "fit01", "pack02"):
        for k, h in load(root / stage / "lock.json").items():
            assert digest(Path(k)) == h
    V = read_q(pack, "blind")
    Y = {tuple(k): t for k, t in zip(rows(pack / "key.jsonl"), V, strict=True)}
    write(out / "panel.jsonl", [dict(x, arm=k[0], i=k[1]) for k, x in Y.items()])
    counts = {}
    for name, D in [("train", read_q(pack, "train")), ("dev", V)]:
        signal = Counter()
        for r in D:
            for b in questions(r):
                signal[
                    str(int(weak(r, b)))
                    + str(int(lex(sentence(r, b))))
                    + str(int(b in r["a"]))
                ] += 1
        counts[name] = signal
    dump(out / "signals.json", counts)
    print(counts)
    summary = {}
    for seed in SEEDS:
        manifest = []
        for p, q in zip(
            rows(root / f"fit01/{seed}/choices.jsonl"),
            rows(root / f"qfit01/{seed}/choices.jsonl"),
            strict=True,
        ):
            a = p["arm"], p["i"]
            assert a == (q["arm"], q["i"])
            if a not in Y:
                continue
            r = Y[a]
            assert r["q"] == p["q"] == q["q"]
            opts = p["picks"] | q["picks"]
            z = {k: score(r, b) for k, b in opts.items()}
            manifest.append(
                dict(arm=a[0], i=a[1], q=r["q"], possible=int(bool(r["a"])), scores=z)
            )
        write(out / f"{seed}.jsonl", manifest)
        summary[seed] = {}
        for arm in ("joint42", "joint314"):
            g = [r for r in manifest if r["arm"] == arm]
            c = {}
            for k in g[0]["scores"]:
                t = Counter()
                for r in g:
                    t.update(r["scores"][k])
                del t["b"]
                c[k] = dict(t)
            contrasts = {}
            for a in ("q_live", "q_weak", "q_positive", "q_supervised", "lex"):
                for b in (
                    "q_fixed",
                    "q_random",
                    "q_length",
                    "question",
                    "static",
                    "full",
                    "lex",
                    "ask110",
                ):
                    if a == b:
                        continue
                    contrasts[a + "-" + b] = {
                        key: interval(
                            [r["q"] for r in g],
                            [r["scores"][a][key] - r["scores"][b][key] for r in g],
                        )
                        for key in ("turn", "any", "ok")
                    }
            summary[seed][arm] = dict(
                n=len(g),
                possible=sum(r["possible"] for r in g),
                counts=c,
                delta=contrasts,
            )
            print(
                seed,
                arm,
                [
                    c[k]["turn"]
                    for k in (
                        "full",
                        "question",
                        "static",
                        "ask110",
                        "lex",
                        "q_weak",
                        "q_live",
                        "q_fixed",
                        "q_length",
                        "q_supervised",
                    )
                ],
            )
    dump(out / "results.json", summary)
    dump(
        out / "receipt.json",
        {
            str(f): digest(f)
            for f in [
                Path(__file__),
                LAB / "blind_questions.txt",
                out / "results.json",
                root / "qfit01/lock.json",
                out / "panel.jsonl",
            ]
        },
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
