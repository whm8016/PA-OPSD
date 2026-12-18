"""All training labels are read from the training split. Save policies before dev audit."""

import sys, re
from pathlib import Path
from collections import Counter
from . import model
from .model import read_tags, outcome, make, choose, fit, simple
from .pack import digest, load, rows, write, dump, salt, LAB

SEEDS = [1216, 42, 314, 2718, 2026]


def groups(tr, seed):
    stems = [re.sub(r"\s", "", t["stem"]) for t in tr]
    order = sorted(set(stems), key=lambda s: salt(seed, s))
    return [
        [i for i, x in enumerate(stems) if order.index(x) % 4 == j] for j in range(4)
    ]


def run(out, short=False):
    out.mkdir()
    root = out.parent
    pack = root / "pack02"
    for f, h in load(pack / "lock.json").items():
        assert digest(Path(f)) == h
    tr = read_tags(pack, "train")
    X = {k: [make(r, k, True) for r in tr] for k in ("full", "length")}
    train = X["full"]

    def valid(i):
        y = train[i]["y"]
        return y.any() and not y.all()

    def check(batch, m):
        z = Counter()
        for i in batch:
            x = train[i]
            z.update(outcome(tr[i], x["B"][choose(x, m)]))
        return dict(z)

    paths = [
        Path(__file__),
        Path(model.__file__),
        LAB / "train.txt",
        pack / "lock.json",
        root / "模型约定.md",
    ]
    if short:
        ids = [i for i in groups(tr, SEEDS[0])[0] if valid(i)][:4]
        assert len(ids) == 4
        m = fit([train[i] for i in ids])
        dump(out / "smoke.json", m)
        assert load(out / "smoke.json") == m
        info = dict(
            ids=ids, before=check(ids, None), after=check(ids, m), loss=m["log"]
        )
        dump(out / "check.json", info)
        dump(out / "lock.json", {str(f): digest(f) for f in paths})
        print(info)
        return
    for f, h in load(root / "short01/lock.json").items():
        assert digest(Path(f)) == h
    table = [simple(r) for r in tr]
    static = {
        k: sum(outcome(r, t[k])["ok"] for r, t in zip(tr, table, strict=True))
        for k in table[0]
    }
    best = max(static, key=static.get)
    dump(out / "static.json", dict(scores=static, selected=best))
    print(
        "training eligible", sum(valid(i) for i in range(len(tr))), best, static[best]
    )
    dev = rows(pack / "all.jsonl")
    test = {k: [make(r, k, False) for r in dev] for k in X}
    for seed in SEEDS:
        batches = groups(tr, seed)
        gate = batches[-1]
        methods = ("live", "fixed", "length", "random", "shuffle", "all")
        models = {}
        logs = []
        mem = {k: [] for k in methods}
        cur = {k: None for k in methods}
        deployed = None
        kept = 0
        for stage, batch in enumerate(batches[:3], 1):
            pool = [i for i in batch if valid(i)]
            event = {}
            live = None
            for k in methods:
                mode = "length" if k == "length" else "full"

                def priority(i):
                    x = X[mode][i]
                    chosen = choose(x, None if k == "fixed" else cur[k])
                    return (
                        0 if k == "random" else int(x["y"][chosen]),
                        salt(seed, tr[i]["i"]),
                    )

                if k == "shuffle":
                    ids = live
                elif k == "all":
                    ids = pool
                else:
                    ids = sorted(pool, key=priority)[:12]
                if k == "live":
                    live = ids
                mem[k].extend(ids)
                m = fit([X[mode][i] for i in mem[k]], seed if k == "shuffle" else None)
                cur[k] = m
                models[k + str(stage)] = m
                event[k] = dict(ids=ids, loss=m["log"])
            if stage == 1:
                assert cur["live"] == cur["fixed"]
            old = check(gate, deployed)
            new = check(gate, cur["live"])
            if new["ok"] > old["ok"] and new["err"] <= old["err"]:
                deployed = cur["live"]
                kept = stage
            logs.append(
                dict(
                    batch=batch,
                    gate=gate,
                    source=event,
                    before=old,
                    proposal=new,
                    kept=kept,
                )
            )
        models["kept"] = deployed
        dest = out / str(seed)
        dest.mkdir()
        dump(dest / "models.json", models)
        models2 = load(dest / "models.json")
        assert models == models2
        dump(dest / "log.json", logs)
        preds = []
        for i, r in enumerate(dev):
            picks = simple(r)
            picks["static"] = picks[best]
            for k, m in models2.items():
                x = test["length" if k.startswith("length") else "full"][i]
                picks[k] = x["B"][choose(x, m)]
            if r["image"]:
                picks = dict.fromkeys(picks, len(r["ends"]))
            preds.append(dict(i=r["i"], q=r["q"], arm=r["arm"], picks=picks))
        write(dest / "choices.jsonl", preds)
        paths.extend([dest / k for k in ["models.json", "log.json", "choices.jsonl"]])
        print(
            seed,
            [
                (
                    len(t["source"]["live"]["ids"]),
                    len(
                        set(t["source"]["live"]["ids"])
                        & set(t["source"]["fixed"]["ids"])
                    ),
                    t["kept"],
                )
                for t in logs
            ],
        )
    dump(out / "lock.json", {str(f): digest(f) for f in paths + [out / "static.json"]})


if __name__ == "__main__":
    run(Path(sys.argv[1]), "short" in sys.argv)
