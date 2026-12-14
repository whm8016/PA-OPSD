"""Fit and assess privileged step comparators using question-held-out PRM800K pairs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from .benchmark import read, write


NAMES = ("raw", "public", "rank", "paired", "sham", "paired_wrong")


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(matrix):
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def build(source):
    public = {x["case"]: x for x in read(source / "train_public.json")}
    labels = {x["case"]: x for x in read(source / "train_labels.json")}
    folder = source / "bupt_02/train_cuda"
    receipt = read(folder / "complete.json")
    assert receipt["public_sha256"] == digest(source / "train_public.json")
    assert receipt["feature_sha256"] == digest(folder / "features.pt")
    prior = read(source / "formal_01/receipt.json")["bound"]
    assert prior["labels_sha"] == digest(source / "train_labels.json")
    assert prior["feature_sha"] == receipt["feature_sha256"]
    cache = torch.load(folder / "features.pt", weights_only=True, map_location="cpu")
    keys = sorted(public)
    assert set(keys) == set(cache) == set(labels)
    groups = np.array([public[k]["group"] for k in keys])
    rating = np.array([labels[k]["rating"] == 1 for k in keys], dtype=float)
    pairs = defaultdict(list)
    for i, k in enumerate(keys):
        assert labels[k]["rating"] in (-1, 1) and labels[k]["group"] == groups[i]
        pairs[labels[k]["pair"]].append(i)
    sibling = np.full(len(keys), -1)
    for a, b in pairs.values():
        left, right = public[keys[a]], public[keys[b]]
        assert groups[a] == groups[b] and left["steps"][:-1] == right["steps"][:-1]
        assert left["question"] == right["question"] and rating[a] != rating[b]
        sibling[a], sibling[b] = b, a
    assert np.all(sibling >= 0)
    logits = np.array([float(cache[k]["raw"][-1]) for k in keys])
    hidden = normalized(np.stack([cache[k]["hidden"][-1].double().numpy() for k in keys]))
    assert np.isfinite(hidden).all() and np.isfinite(logits).all()
    features = np.column_stack((logits, 4 * hidden))
    return keys, groups, pairs, sibling, rating, features


def unrelated(ids, groups):
    # IDs are in public case hash order. Rotate only within the current partition.
    for offset in range(1, len(ids)):
        donor = np.roll(ids, offset)
        if np.all(groups[ids] != groups[donor]):
            return donor
    raise ValueError("no cross-question permutation for this partition")


def both(features, ids, other):
    x = features[ids]
    diff = x - features[other]
    return np.column_stack((x, diff[:, 0], 4 * normalized(diff[:, 1:])))


def fit(x, y, limit=250, intercept=True):
    """Minimize summed Bernoulli NLL plus half squared weights (C=1)."""
    def objective(params):
        weights = params[:-1]
        logits = x @ weights + params[-1] * intercept
        error = expit(logits) - y
        loss = np.logaddexp(0., (1 - 2 * y) * logits).sum() + .5 * weights @ weights
        grad = np.r_[x.T @ error + weights, error.sum() * intercept]
        return loss, grad

    start = np.zeros(x.shape[1] + 1)
    initial_loss, initial_grad = objective(start)
    assert np.linalg.norm(initial_grad) > 0
    opt = minimize(objective, start, jac=True, method="L-BFGS-B",
                   options={"maxiter": limit, "ftol": 1e-12, "gtol": 1e-6})
    if not opt.success and limit > 2:
        raise RuntimeError(opt.message)
    assert opt.nit > 0 and opt.fun < initial_loss and np.linalg.norm(opt.x) > 0
    audit = dict(steps=int(opt.nit), initial_loss=float(initial_loss), loss=float(opt.fun),
                 grad_initial=float(np.linalg.norm(initial_grad)), grad_final=float(np.linalg.norm(opt.jac)),
                 weight_change=float(np.linalg.norm(opt.x)), examples=len(y))
    return opt.x, audit


def predict(x, w):
    return x @ w[:-1] + w[-1]


def execute(args):
    assert digest(args.design).upper() == "E4BE6EEB3443724F108018A23998ED6647AFB3E513379FB3C01E65A7E9F88C4D"
    keys, groups, pairs, sib, y, x = build(args.source)
    order = sorted(set(groups))
    if args.short:
        order = order[:12]
    split = {g: i % 5 for i, g in enumerate(order)}
    rows = np.array([i for i, g in enumerate(groups) if g in split])
    args.out.mkdir(parents=True, exist_ok=False)
    binding = {"code": digest(Path(__file__)), "design": digest(args.design),
               "feature": read(args.source / "bupt_02/train_cuda/complete.json")["feature_sha256"],
               "labels": digest(args.source / "train_labels.json")}
    if not args.short:
        receipt = read(args.short_receipt)
        assert receipt["short"] and receipt["binding"] == binding and receipt["public_readout"] > 0
    results = []
    models = {}
    records = []
    for fold in (range(1) if args.short else range(5)):
        train = np.array([i for i in rows if split[groups[i]] != fold])
        test = np.array([i for i in rows if split[groups[i]] == fold])
        assert set(groups[train]).isdisjoint(groups[test])
        wrong_train, wrong_test = unrelated(train, groups), unrelated(test, groups)
        left = train[train < sib[train]]
        xx = {"public": x[train], "rank": x[left] - x[sib[left]],
              "paired": both(x, train, sib[train]), "sham": both(x, train, wrong_train)}
        eval_x = {"public": x[test], "rank": x[test], "paired": both(x, test, sib[test]),
                  "sham": both(x, test, wrong_test)}
        z = {"raw": x[test, 0]}
        for name in xx:
            is_rank = name == "rank"
            w, audit = fit(xx[name], y[left] if is_rank else y[train],
                           2 if args.short else 250, not is_rank)
            if is_rank:
                # Absolute calibration uses only the labelled training partition.
                w[-1] = brentq(lambda b: np.mean(expit(x[train] @ w[:-1] + b) - y[train]), -100., 100.)
            z[name] = predict(eval_x[name], w)
            if name == "paired":
                z["paired_wrong"] = predict(eval_x["sham"], w)
            models[f"{fold}_{name}"] = w
            records.append(dict(fold=fold, method=name, **audit))
        for j, i in enumerate(test):
            results.append(dict(case=keys[i], group=groups[i], fold=fold, gold=int(y[i]),
                                sibling=keys[sib[i]], donor=keys[wrong_test[j]],
                                logits={a: float(z[a][j]) for a in NAMES}))
    assert len({r["case"] for r in results}) == len(results)
    if not args.short:
        assert len(results) == len(keys)
    np.savez(args.out / "teacher_heads.npz", **models)
    write(args.out / "folds.json", split)
    write(args.out / "readout.json", results)
    write(args.out / "updates.json", records)
    write(args.out / "receipt.json", dict(binding=binding, short=args.short, public_readout=len(results),
          training_questions=len(order), updates=len(records), policy_student_updates=0, external_calls=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("source", "design", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--short", action="store_true")
    parser.add_argument("--short-receipt", type=Path)
    with threadpool_limits(limits=2):
        execute(parser.parse_args())
