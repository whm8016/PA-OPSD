"""Two retrieval targets: record citation and reusable method under matched slot swaps."""

import hashlib
from collections import defaultdict

import numpy as np

from .experiment import data, dump, inputs, lines, packet, root, start
from .features import fields, ranked
from .learn import fit_choice, matrix, select
from .selective import parent


def intervene(current, history, exact_tags=False):
    cur = fields(current)
    groups = defaultdict(list)
    for j, t in enumerate(history):
        h = fields(t)
        if (
            h["date"] < cur["date"]
            and h["qid"] != cur["qid"]
            and set(cur["concepts"]) & set(h["concepts"])
        ):
            tags = tuple(sorted(h["concepts"])) if exact_tags else ()
            groups[(h["result"], tags)].append(j)
    new = list(history)
    mapping = list(range(len(history) + 1))
    for indices in groups.values():
        for j, k in zip(indices, reversed(indices), strict=True):
            new[j] = (
                history[k].rsplit("\n时间: ", 1)[0]
                + "\n时间: "
                + history[j].rsplit("\n时间: ", 1)[1]
            )
            mapping[j + 1] = k + 1
    return new, mapping


def swapped(r, cur, hist, new, mapping):
    # Slot features move with the time. Content features and IDs move with the item.
    q = ranked({"history_info": new, "question_info": cur}, 3)
    base = {k: [item["position"] for item in v] for k, v in q.items()}
    lookup = {b["pos"]: b for b in r["pool"]}
    result = []
    for slot, p in lookup.items():
        obj = lookup[mapping[slot]]
        x = list(obj["x"])
        assert x[3:5] == p["x"][3:5]
        for i in (5, 6, 16):
            x[i] = p["x"][i]
        x[13] = x[0] * np.exp(-x[5])
        x[14] = x[1] * np.exp(-x[5])
        result.append(dict(obj, pos=slot, x=x))
    return dict(r, pool=result, base=base)


def robust(r, models):
    pred = select(r, models)
    x = matrix(r)
    if not len(x):
        return {**r["base"], **pred, "stable": [], "reserved": []}
    # Exact expected linear score with nuisance slots uniformly exchanged in each stratum.
    # Remove tie-sensitive BM25/tag winners. Keep slot means within each stratum.
    x[:, 24:] = 0.0
    for linked in (0, 1):
        for success in (0, 1):
            ix = (x[:, 3] == linked) & (x[:, 4] == success)
            if not ix.any():
                continue
            factor = np.exp(-x[ix, 5]).mean()
            for i in (5, 6, 16):
                x[ix, i] = x[ix, i].mean()
            x[ix, 13] = x[ix, 0] * factor
            x[ix, 14] = x[ix, 1] * factor
    w = np.mean([models[k]["w"] for k in ("reason", "content")], axis=0)
    score = x @ w
    # Stable tie break depends only on static features; an exact tie is not evidence.
    order = sorted(
        range(len(x)),
        key=lambda j: (
            -score[j],
            -x[j, 1],
            -x[j, 0],
            hashlib.sha256(r["pool"][j]["q"].encode()).hexdigest(),
        ),
    )
    stable = [r["pool"][j]["pos"] for j in order[:3]]
    reserved = list(dict.fromkeys(stable[:1] + pred["joint"] + stable))[:3]
    return {**r["base"], **pred, "stable": stable, "reserved": reserved}


def measure(rows):
    summary = {}
    for k in ("reason", "content", "method"):
        valid = [r for r in rows if r.get(k)]
        if not valid:
            continue
        z = {}
        for m in valid[0]["orig"]:

            def hit(r, v, t, k=k, m=m):
                return bool(set(r[k]) & set(r[v][m][:t]))

            z[m] = dict(
                n=len(valid),
                **{
                    v: [sum(hit(r, v, t) for r in valid) for t in (1, 2, 3)]
                    for v in ["orig", "swap"]
                },
                stable1=sum(r["orig"][m][:1] == r["swap"][m][:1] for r in valid),
                both3=sum(hit(r, "orig", 3) and hit(r, "swap", 3) for r in valid),
            )
        summary[k] = z
    return summary


def run(out):
    R, raw = inputs()
    cfg = data.read_json(parent / "config.json")
    method_file = root / "conditional_memory_20261211_r3/evidence_verified/rows.jsonl"
    annotations = {r["id"]: r for r in data.read_jsonl(method_file)}
    assert len(annotations) == 84
    dump(
        out / "config.json",
        {
            "ids": cfg["ids"],
            "method_source": data.digest(method_file),
            "folds": cfg["folds"],
            "seed": 42,
            "labels": "method targets frozen, mirrored among strictly prior same-outcome shared-tag slots",
        },
    )
    models = data.read_json(parent / "ranker.json")
    trainrefs = [data.assistant_target(r) for r in raw[:420]]
    group = {}
    for j, q in enumerate(cfg["folds"]["folds"]):
        rows = [R[i] for i in q["fit"]]
        refs = [trainrefs[i] for i in q["fit"]]
        m = {k: fit_choice(rows, refs, k) for k in ["reason", "content"]}
        dump(out / f"fold{j}.json", m)
        group.update({i: m for i in q["held"]})
    records = []
    for i, (r, p) in enumerate(zip(R, raw, strict=True)):
        if i < 420 and r["id"] not in annotations:
            continue
        model = group[i] if i < 420 else {k: models[k] for k in ["reason", "content"]}
        cur, hist = packet.tb.cc.unpack(p)
        new, mapping = intervene(cur, hist)
        assert packet.tb.offline.history_statistics(
            hist, cur
        ) == packet.tb.offline.history_statistics(new, cur)
        before = robust(r, model)
        other = swapped(r, cur, hist, new, mapping)
        after = {
            n: [mapping[j] for j in pos] for n, pos in robust(other, model).items()
        }
        records.append(
            {
                "id": r["id"],
                "qid": r["qid"],
                "orig": before,
                "swap": after,
                "changed": sum(j != m for j, m in enumerate(mapping)),
                "index": i,
            }
        )
    lines(out / "blind.jsonl", records)
    assert len(records) == 364
    tests = {r["id"]: r for r in data.read_jsonl(parent / "paired.jsonl")}
    for r in records:
        if r["index"] < 420:
            ref = annotations[r["id"]]
            assert str(ref["current_qid"]) == r["qid"]
            r["method"] = ref["annotated_positions"]
            assert [j["position"] for j in ref["ranked"]["alternating"]] == r["orig"][
                "alternating"
            ]
        else:
            z = tests[r["id"]]
            assert z["ranks"]["joint"] == r["orig"]["joint"]
            for k in ["reason", "content"]:
                r[k] = z[k]
    lines(out / "paired.jsonl", records)
    result = {
        n: measure(v)
        for n, v in [
            ("method84", records[:84]),
            ("stage", records[84:224]),
            ("dev", records[224:]),
        ]
    }
    dump(out / "summary.json", result)
    for k, v in result.items():
        for task, a in v.items():
            print(
                k,
                task,
                {
                    m: (z["orig"][2], z["swap"][2], z["both3"], z["stable1"])
                    for m, z in a.items()
                    if m in ["alternating", "bm25", "joint", "stable", "reserved"]
                },
            )


if __name__ == "__main__":
    start(run)
