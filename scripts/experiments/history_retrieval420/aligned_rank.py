"""Grouped citation retrieval on official public prefixes. No targets in inference."""
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .cardpool import lines
from .live import fields, packet
from .live_data import B, FOLD, SRC
from .live_fit import train
from .live_gpu import dump, read, rows, sha
from .official_policy import ranking, select
from ..study_cards.harness.learn import mentioned

SOURCE = B / "official_harness_20261222_r2"
OUT = B / "aligned_harness_20261222_r1"
MODES = ("base", "within", "relative", "blend")


def expanded(x):
    """Per-query relative features. No cross-person state, no numeric question IDs."""
    if not len(x):
        return np.empty((0, 59))
    right = x[:, 4] > 0
    extra = []
    for col in (3, 27, 28, 29):
        # Newest and oldest evidence per match group, plus newest of the same outcome.
        mask = x[:, col] > 0
        rev = np.cumsum(mask[::-1])[::-1]
        correct = np.cumsum((mask & right)[::-1])[::-1]
        by_result = np.where(right, correct, rev - correct)
        extra.extend([mask / np.maximum(rev, 1), mask / np.maximum(by_result, 1),
                      mask & (np.cumsum(mask) == 1)])
    tied = x[:, 5] == 0
    shared = x[:, 3] > 0
    extra.extend([tied, tied & right, np.log1p(1440 * np.expm1(x[:, 5])) / 5,
                  right * x[:, 27], right * x[:, 29], right * x[:, 32]])
    for col in (9, 26, 33):
        for group in (shared, shared & right):
            v = x[:, col] * group
            extra.append((v > 0) & (v == v.max()))
    return np.column_stack((x, *extra))


def subset(r, extended):
    idx = np.flatnonzero(r["x"][:, 3])
    x = r["x"][idx]
    return {"pool": [r["pool"][i] for i in idx], "x": expanded(x) if extended else x}


def _order(r, scores):
    used = set()
    out = []
    for i in np.argsort(-scores, kind="stable"):
        p = r["pool"][i]
        x = r["x"][i]
        if p["q"] in used or not (x[3] or x[29] or x[30] or x[32] or x[1] > .1):
            continue
        used.add(p["q"])
        out.append(dict(q=p["q"], pos=p["pos"], score=float(scores[i])))
    return out


def rank_public(r, base_weights, model, limit=None):
    """Rank related, distinct old questions. Default budget exactly matches release02."""
    base = r["x"] @ base_weights
    original = ranking(r, base_weights)
    compact = select(original, .15)
    if limit is None and model["mode"] == "base":
        return compact
    if limit is None:
        limit = len(compact)
    if not isinstance(limit, int) or limit < 0:
        raise ValueError("Expected a nonnegative limit")
    if not limit:
        return []
    if model["mode"] not in MODES:
        raise ValueError("Unsupported rank model")
    if model["mode"] == "base":
        return _order(r, base)[:limit]
    s = subset(r, model["mode"] != "within")
    z = s["x"] @ model["weights"]
    if model["mode"] == "blend":
        z = (z + base[r["x"][:, 3] > 0]) / 2
    result = _order(s, z)
    used = {p["q"] for p in result}
    # Keep the existing related fallback for new topics with no shared tag.
    if len(result) < limit:
        result.extend(p for p in _order(r, base) if p["q"] not in used)
    return result[:limit]


def fit(data, targets, ids, mode):
    if mode == "base":
        return dict(mode=mode)
    train_rows = [subset(data[i], mode != "within") for i in ids]
    result = train(train_rows, [targets[i] for i in ids], [])
    assert result["final_grad"] < .01
    return dict(mode=mode, **result)


def predict(r, w, model, compact):
    selected = rank_public(r, w, model)
    assert len(selected) == len(compact["chosen"])
    if model["mode"] == "base":
        assert selected == [x for x in compact["trace"] if x["q"] in compact["chosen"]]
    return dict(main=selected, order=rank_public(r, w, model, 10))


def evaluate(targets, pred, modes, out, split):
    report = {}
    for mode in modes:
        scores = {}
        for budget in (0, 1, 2, 3, 4, 5, 8, 10):
            shown = hits = refs = exact = any_hits = full = labelled = wins = losses = 0
            for t in pred:
                g = targets[t["id"]]
                a = t[mode]
                b = t["base"]
                chosen = a["order"][:budget] if budget else a["main"]
                ref = b["order"][:budget] if budget else b["main"]
                assert len(chosen) == len(ref)
                q = {p["q"] for p in chosen}
                assert len(q) == len(chosen)
                hit = len(q & g)
                old = len(g & {p["q"] for p in ref})
                wins += hit > old
                losses += hit < old
                hits += hit
                shown += len(chosen)
                refs += len(g)
                labelled += bool(g)
                any_hits += hit > 0
                full += bool(g) and g <= q
                exact += bool(g) and g == q
            scores[str(budget or "main")] = dict(
                n=len(pred), labelled=labelled, refs=refs, shown=shown, hits=hits,
                any=any_hits, full=full, exact=exact, wins=wins, losses=losses)
        report[mode] = scores
        print(split, mode, scores["main"], flush=True)
    dump(out / f"{split}_metrics.json", report)
    lines(out / f"{split}_scored.jsonl", [dict(**t, gold=sorted(targets[t["id"]])) for t in pred])
    return report


def run(out):
    fit_dir = SOURCE / "fit420"
    release = SOURCE / "release02"
    pool = SOURCE / "pool01/features.joblib"
    labels = SRC / "sft_memory_first.jsonl"
    paths = [Path(__file__), FOLD, labels, pool, release / "bundle/policy.json",
             *(fit_dir / f"rank{j}.json" for j in range(6)),
             *(release / f"{k}_compact.jsonl" for k in ("train", "dev"))]
    dump(out / "config.json", dict(
        cpu=True, api=0, seed="deterministic", candidates=MODES, threshold=.15,
        selection="OOF main hits, full, top3 hits; ties favor baseline",
        inputs={str(p): sha(p) for p in paths}))
    assert sha(pool) == read(SOURCE / "pool01/status.json")["pool"]
    assert read(release / "bundle/policy.json")["threshold"] == .15
    data = joblib.load(pool)
    tr = rows(labels)
    folds = read(FOLD)
    ids = [r["id"] for r in data]
    assert len(ids) == len(set(k.split("||")[0] for k in ids)) == 560
    assert ids[:420] == folds["ids"] == [t["sample_id"] for t in tr]
    dump(out / "manifest.json", dict(ids=ids, folds=folds["folds"]))
    targets = [packet.data.assistant_target(t) for t in tr]
    compact = rows(release / "train_compact.jsonl") + rows(release / "dev_compact.jsonl")
    assert ids == [t["id"] for t in compact]
    train_gold = {r["id"]: mentioned(t["content"]) & {p["q"] for p in r["pool"]}
                  for r, t in zip(data[:420], targets, strict=True)}
    assert sum(map(len, train_gold.values())) == 392
    qids = [fields(r["now"])["qid"] for r in data]

    def fold(j, fit_ids, held, modes):
        assert set(fit_ids) <= set(range(420)) and not set(fit_ids) & set(held)
        assert not {qids[i] for i in fit_ids} & {qids[i] for i in held}
        w = read(fit_dir / f"rank{j}.json")["weights"]
        models = {}
        for mode in modes:
            if mode == "blend" and "relative" in models:
                models[mode] = {**models["relative"], "mode": "blend"}
            else:
                models[mode] = fit(data, targets, fit_ids, mode)
        dump(out / f"models{j}.json", models)
        return [dict(i=i, id=ids[i], fold=j, **{
            m: predict(data[i], w, model, compact[i]) for m, model in models.items()
        }) for i in held]

    oof = []
    for j, f in enumerate(folds["folds"], 1):
        oof.extend(fold(j, f["fit"], f["held"], MODES))
    oof.sort(key=lambda t: t["i"])
    assert [t["id"] for t in oof] == ids[:420]
    lines(out / "train.jsonl", oof)
    scores = evaluate(train_gold, oof, MODES, out, "train")
    chosen = max(MODES, key=lambda m: (
        scores[m]["main"]["hits"], scores[m]["main"]["full"], scores[m]["3"]["hits"]))
    modes = list(dict.fromkeys(("base", chosen)))
    dump(out / "selection.json", dict(chosen=chosen, train=sha(out / "train.jsonl")))
    dev = fold(0, list(range(420)), list(range(420, 560)), modes)
    lines(out / "dev.jsonl", dev)
    blind = sha(out / "dev.jsonl")
    dump(out / "frozen.json", dict(dev=blind, model=sha(out / "models0.json")))
    references = SOURCE / "align03/dev.jsonl"
    dev_gold = {t["id"]: set(t["gold"]) for t in rows(references)}
    assert list(dev_gold) == ids[420:] and sum(map(len, dev_gold.values())) == 132
    evaluate(dev_gold, dev, modes, out, "dev")
    assert sha(out / "dev.jsonl") == blind
    return dict(ok=True, api=0, gpu=0, train=420, dev=140, chosen=chosen,
                dev_reference=sha(references), dev_predictions=blind)


if __name__ == "__main__":
    directory = OUT / sys.argv[1]
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "run.log").open("x", encoding="utf8") as log, redirect_stdout(log), threadpool_limits(1):
        try:
            result = run(directory)
        except BaseException:
            traceback.print_exc(file=log)
            dump(directory / "status.json", dict(ok=False))
            raise
        dump(directory / "status.json", result)
