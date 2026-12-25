"""Read probability changes on identical prefixes. This cannot estimate the effect of retraining."""

from statistics import mean
from collections import Counter
from . import *
from .audit import trace
import sys


def compare(root):
    assert read(root / "forward/verified.json")["n"] == 420
    s = rows(root / "prepared/tasks.jsonl")
    outputs = rows(root / "forward/result/replay.jsonl")
    selected = {}
    for r, t in zip(s, outputs, strict=True):
        v = t["views"]
        if not r["forced"]:
            assert v["original"] == v["no_opener"]
        assert t["idx"] == r["idx"] and all(
            a["offset"] == len(r["views"][k]) - 1 for k, a in v.items()
        )
        assert not any(v["public"]["kl"])
        for arm, x in v.items():
            assert len(x["logp"]) == len(x["best"]) == len(x["kl"]) == 64
    for group, subset in [
        ("all", list(range(420))),
        ("forced", [i for i, x in enumerate(s) if x["forced"]]),
        ("other", [i for i, x in enumerate(s) if not x["forced"]]),
    ]:
        selected[group] = {}
        for tag in ("public", "original", "no_opener", "optional"):
            pairs = [(s[i], outputs[i]["views"][tag]) for i in subset]
            ds = [
                (
                    r["idx"],
                    sum(
                        x["logp"][j] - outputs[r["idx"]]["views"]["public"]["logp"][j]
                        for j in r["pos"]
                    ),
                )
                for r, x in pairs
                if r["pos"]
            ]
            kl = [x["kl"] for r, x in pairs]
            first = sum(sum(v[:8]) for v in kl)
            rest = sum(sum(v[8:]) for v in kl)
            selected[group][tag] = dict(
                n=len(pairs),
                phrase_n=len(ds),
                preferred=sum(x > 1e-6 for _, x in ds),
                weakened=sum(x < -1e-6 for _, x in ds),
                mean_log_ratio=mean(x for _, x in ds) if ds else None,
                top_start=Counter(decode([x["best"][0]]) for r, x in pairs),
                prefix_share=first / (first + rest) if first + rest else None,
                weighted_prefix_share=3 * first / (3 * first + rest)
                if first + rest
                else None,
                mean_kl=(first + rest) / (64 * len(kl)),
                weighted_kl=(first * 3 + rest) / (80 * len(kl)),
            )
    dump(root / "comparison.json", selected)
    print(selected["all"])


def verify_short(root, arms):
    data = rows(root / "prepared/tasks.jsonl")
    dev = rows(PANEL / "sft420.jsonl")
    out = {}
    for arm in arms:
        p = root / arm / "result"
        receipt = read(root / arm / "returned.json")
        assert receipt["exit"] == 0 and all(
            sha(root / arm / k) == v for k, v in receipt["files"].items()
        )
        assert (
            read(p / "done.json")["updates"] == 1
            and read(p / "done.json")["changed"] == 196
        )
        tr = rows(p / "traces.jsonl")
        ds = rows(p / "outputs.jsonl")
        assert [x["idx"] for x in ds] == [x["idx"] for x in tr] and len(tr) == 4
        flags = []
        for x, y in zip(tr, ds):
            t = data[x["idx"]]
            assert x["offset"] == len(t["views"]["public"]) - 1
            assert len(x["grad"]) == len(x["weights"]) == len(x["tokens"])
            if arm in ("citation", "phrase", "both"):
                assert t["gold"] == x["tokens"]
                assert [int(a > 0) for a in x["weights"]] == t["mask"][arm]
            else:
                assert x["tokens"] == t["y"]
                assert all(
                    abs(w - ((3 if i < 8 else 1) / 80 if arm != "uniform" else 1 / 64))
                    < 1e-7
                    for i, w in enumerate(x["weights"])
                )
            assert all((g == 0) == (w == 0) for g, w in zip(x["grad"], x["weights"]))
            flags.append(
                dict(
                    idx=y["idx"],
                    ended=y["tokens"][-1] == 151645,
                    **trace(dev[y["idx"]]["public"], y["content"]),
                )
            )
        out[arm] = dict(
            step=rows(p / "steps.jsonl")[0],
            n=sum(len(x["grad"]) for x in tr),
            nonzero=sum(v > 0 for x in tr for v in x["grad"]),
            max_gradient_error=max(x["error"] for x in tr),
            flags=flags,
        )
    dump(root / "short_check.json", out)
    print({k: {a: b for a, b in v.items() if a != "flags"} for k, v in out.items()})


if __name__ == "__main__":
    r = OUT / sys.argv[1]
    if len(sys.argv) > 2:
        verify_short(r, sys.argv[2:])
    else:
        compare(r)
