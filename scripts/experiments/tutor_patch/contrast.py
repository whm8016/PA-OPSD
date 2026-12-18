"""Does same-context comparison remove the tendency to flag detailed mathematics?"""

from pathlib import Path
import sys, re
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from .prepare import rows, load, dump, write, digest, LAB, H, salt
from .locate import targets, featurize, read_tags, optimize, predict
from ..tutor_handoff.evaluate import interval
from ..tutor_handoff.pack import LAB as OLD
from .analyze import win
from ..tutor_handoff.learn import SEEDS


def modified(r, s, t):
    j = r["e"]
    end = r["ends"][j - 1]
    start = 0 if j == 1 else r["ends"][j - 2]
    assert r["t"][start:end].count(s) == 1
    q = r["t"][:start] + r["t"][start:end].replace(s, t) + r["t"][end:]
    return dict(
        t=q,
        stem=r["stem"],
        ends=[b + (len(t) - len(s)) * (k >= j) for k, b in enumerate(r["ends"], 1)],
    )


def items():
    train = read_tags(H / "pack02", "train")
    data = load(LAB / "train.json")
    assert sorted(i for i, *_ in data) == [
        i for i, r in enumerate(train) if r["e"] and i not in (8, 63)
    ]
    return [
        (j, train[j], modified(train[j], s, t), modified(train[j], s, u))
        for j, s, t, u in data
    ]


def model(tr, kind, mode, reverse):
    fs = []
    wts = []
    for i, x, y, z in tr:
        for b in [x] if mode == "original" else [z] if mode == "wording" else [x, z]:
            pair = [featurize(r, x["e"], kind) for r in (b, y)]
            if reverse and int(salt(reverse, i)[0], 16) % 2:
                pair.reverse()
            fs.extend(pair)
            wts.append(0.5 if mode == "both" else 1.0)
    v = DictVectorizer()
    M = v.fit_transform(fs)
    assert sum(wts) == len(tr)
    w, log = optimize(M[::2] - M[1::2], np.array(wts))
    return dict(log=log, w=dict(zip(v.get_feature_names_out().tolist(), w.tolist())))


def score(r, kind, w):
    return predict(
        [
            sum(w.get(k, 0) * a for k, a in featurize(r, j, kind).items())
            for j in range(len(r["ends"]) + 1)
        ]
    )


def main(out, short):
    out.mkdir()
    root = out.parent
    paths = [
        Path(__file__),
        LAB / "train.json",
        OLD / "train.txt",
        root / "配对训练约定.md",
        root / "校正.md",
        root / "prep01/manifest.json",
        Path(__file__).with_name("locate.py"),
    ]
    tr = items()
    if short:
        tr = tr[:5]
    else:
        for k, h in load(root / "cshort01/lock.json").items():
            assert digest(Path(k)) == h
    write(
        out / "examples.jsonl",
        [
            dict(
                i=i,
                q=x["q"],
                **{
                    k: r["t"][([0] + r["ends"])[x["e"] - 1] : r["ends"][x["e"] - 1]]
                    for k, r in zip(["original", "fix", "wording"], [x, y, z])
                },
            )
            for i, x, y, z in tr
        ],
    )
    models = {}
    for kind in ("rich", "len"):
        for mode in ("both", "original", "wording"):
            if short and (kind != "rich" or mode != "both"):
                continue
            if kind == "len" and mode != "both":
                continue
            models[kind + "_" + mode] = model(tr, kind, mode, None)
    if not short:
        for seed in SEEDS:
            models["rich_shuffle" + str(seed)] = model(tr, "rich", "both", seed)
    dump(out / "weights.json", models)
    assert models == load(out / "weights.json")
    print(models["rich_both"]["log"])
    if not short:
        dev = targets(root)
        predictions = [
            dict(
                i=r["i"],
                arm=r["arm"],
                q=r["q"],
                scores={
                    k: score(r, k.split("_")[0], v["w"]) for k, v in models.items()
                },
            )
            for r in dev
        ]
        write(out / "pred.jsonl", predictions)
    dump(
        out / "lock.json",
        {str(f): digest(f) for f in paths + sorted(out.glob("*.json*"))},
    )


def audit(out, src):
    out.mkdir()
    root = out.parent
    for k, h in load(src / "lock.json").items():
        assert digest(Path(k)) == h
    pred = {(x["i"], x["arm"]): x for x in rows(src / "pred.jsonl")}
    lab = {(x["i"], x["arm"]): x for x in rows(H / "verify02/cases.jsonl")}
    plan = rows(root / "prep01/plan.jsonl")
    res = {}
    for name in load(src / "weights.json"):
        table = {}
        for k in ("original", "wording"):
            for local in (False, True):
                subset = []
                for r in plan:
                    i = r["i"]
                    j = r["e"]
                    a, b, c = [
                        pred[i, z]["scores"][name]
                        for z in ["joint42", "wording", "fix"]
                    ]
                    u = a if k == "original" else b
                    if local:
                        bounds = [0] + lab[i, "joint42"]["ends"]
                        if len({len(x["scores"]) for x in (a, b, c)}) != 1 or not any(
                            t["l"] < bounds[j] and t["r"] > bounds[j - 1]
                            for t in r["spans"]
                        ):
                            continue
                    x, y = (
                        (u["scores"][j], c["scores"][j])
                        if local
                        else (u["risk"], c["risk"])
                    )
                    subset.append((r["q"], win(round(x, 10), round(y, 10))))
                qs, vals = zip(*subset)
                table[k + ("_local" if local else "")] = dict(
                    wins=vals.count(1), ties=vals.count(0.5), **interval(qs, vals)
                )
        for arm in ("joint42", "joint314"):
            hit = 0
            for key, r in lab.items():
                if key[1] != arm or not r["e"]:
                    continue
                t = pred[key]["scores"][name]["scores"][1:]
                hit += int(1 + np.argmax(t) == r["e"])
            table[arm] = hit
        res[name] = table
        print(
            name,
            [
                round(table[k]["mean"], 3)
                for k in ["original", "original_local", "wording", "wording_local"]
            ],
            table["joint42"],
            table["joint314"],
        )
    dump(out / "results.json", res)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] != "short":
        audit(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        main(Path(sys.argv[1]), "short" in sys.argv)
