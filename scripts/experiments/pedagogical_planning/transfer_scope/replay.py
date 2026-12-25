"""Exact replay with crossed history visibility and training condition."""

from collections import Counter

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ..event_readout.features import comparison, summary
from ..event_readout.learn import Readout
from ..event_readout.score import metrics
from .common import (
    LABELS,
    go,
    inputs,
    lines,
    new,
    old,
    read,
    release,
    root,
    struct,
    write,
)


def run(out):
    torch.set_num_threads(2)
    items = {v["question_id"]: v for v in read(release / "items.jsonl")}
    pairs = list(read(new / "pairs.jsonl"))
    table = {v["q"]: v for v in read(struct / "items.jsonl")}
    teacher = list(read(new / "train420.jsonl"))
    cards = list(read(root / "teacher_clean_20261219_r1/cards01/public.jsonl"))
    data = []
    features = []
    for i, (r, h, c, t) in enumerate(inputs()):
        n = r["n"]
        q = r["qid"]
        if i < 420:
            assert (
                teacher[i]["sample_id"] == cards[i]["id"] == r["id"]
                and q == teacher[i]["current"]
            )
        data.append(
            {
                "id": r["id"],
                "qid": q,
                "cluster": r["cluster"],
                "split": r["split"],
                "n": n,
                "old_math": r["math"],
                "manual": table.get(q, {}).get("status", "未收录"),
                "seen_pair": any(v["current"] == q for v in pairs),
                "related_tie": sum(bool(c["tags"] & v["tags"]) for v in h[n:]),
                "gold": t[0] if t else None,
                "diagnosis": {},
                "prob": {},
                "seed": {},
            }
        )
        features.append((comparison(h, c, items), summary(h, c), summary(h[:n], c)))
    assert len(data) == 700 and len(pairs) == 931
    lines(out / "samples.jsonl", data)
    x, p, s = map(np.array, zip(*features))
    valid = np.arange(199)[None, :] < np.array([r["n"] for r in data])[:, None]
    archive = old / "fit01"
    base = np.load(archive / "scores.npz")
    errors = {}
    for view in ["prefix", "strict"]:
        scale = np.load(archive / f"{view}_scale.npz")
        for arm in ["joint", "contrast", "stats"]:
            models = []
            for seed in [42, 137, 2026]:
                net = Readout()
                net.load_state_dict(
                    torch.load(archive / f"{view}_{arm}_{seed}.pt", weights_only=True)
                )
                models.append(net.eval())
            for obs, stats, mask in [
                ("prefix", p, np.ones_like(valid)),
                ("strict", s, valid),
            ]:
                z = (stats - scale["mean"]) / scale["scale"]
                tensors = tuple(
                    torch.from_numpy(a)
                    for a in (z, x if arm != "stats" else np.zeros_like(x), mask)
                )
                with torch.inference_mode():
                    probs = np.stack([m(*tensors).softmax(1).numpy() for m in models])
                avg = probs.mean(0)
                key = f"{view}_{arm}_{obs}"
                if obs == view:
                    errors[key] = float(np.max(abs(avg - base[f"{view}_{arm}"])))
                    assert errors[key] < 1e-5 and np.array_equal(
                        avg.argmax(1), base[f"{view}_{arm}"].argmax(1)
                    )
                for j, r in enumerate(data):
                    r["prob"][key] = avg[j].tolist()
                    r["diagnosis"][key] = LABELS[avg[j].argmax()]
                    r["seed"][key] = probs[:, j].argmax(1).tolist()
    lines(out / "frozen.jsonl", data)
    for r, orig in zip(data[420:], read(old / "audit01/paired.jsonl"), strict=True):
        assert r["id"] == orig["id"]
        r["gold"] = orig["gold"]
        r["baseline"] = orig["diagnosis"]["released"]
    result = {"replay_errors": errors, "pairs": Counter(v["kind"] for v in pairs)}
    for split in ["sft", "stage2", "dev"]:
        sub = [r for r in data if r["split"] == split]
        transfer = [r for r in sub if r["gold"] == LABELS[3]]
        pt = [r for r in sub if r["gold"] in LABELS[2:]]
        result[split] = {
            "all_math": Counter(r["manual"] for r in sub),
            "transfer_math": Counter(r["manual"] for r in transfer),
            "transfer_pair": sum(r["seen_pair"] for r in transfer),
            "transfer_tie": sum(r["related_tie"] > 0 for r in transfer),
            "unique_t": len({r["qid"] for r in transfer}),
            "arms": {},
        }
        for k in sub[0]["diagnosis"]:
            result[split]["arms"][k] = dict(
                **metrics(sub, k),
                tp=sum(r["diagnosis"][k] == LABELS[3] for r in transfer),
                predicted=sum(r["diagnosis"][k] == LABELS[3] for r in sub),
                second=int(
                    sum(np.argsort(-np.array(r["prob"][k]))[1] == 3 for r in transfer)
                ),
                seed_tp=[sum(r["seed"][k][j] == 3 for r in transfer) for j in range(3)],
                pt_auc=float(
                    roc_auc_score(
                        [r["gold"] == LABELS[3] for r in pt],
                        [r["prob"][k][3] / sum(r["prob"][k][2:]) for r in pt],
                    )
                ),
            )
        print(
            split,
            result[split]["transfer_math"],
            [
                (k, a["correct"], a["tp"], round(a["pt_auc"], 2))
                for k, a in result[split]["arms"].items()
            ],
        )
    lines(out / "all.jsonl", data)
    lines(out / "transfer.jsonl", [r for r in data if r["gold"] == LABELS[3]])
    write(out / "summary.json", result)


if __name__ == "__main__":
    go(run)
