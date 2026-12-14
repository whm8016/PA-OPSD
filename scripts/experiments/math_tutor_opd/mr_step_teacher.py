"""Cross-fit step teachers with or without a private reference solution."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from .benchmark import read, write
from .human_step_policy import bundle
from .human_step_features import sha

MODES = ("public", "matched", "shuffled")
TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+|[+*/=−×÷^-]", re.I)


@lru_cache(maxsize=160000)
def signature(text):
    words = TOKEN.findall(text.lower())
    numbers = frozenset(w for w in words if w[0].isdigit())
    operators = frozenset(w for w in words if not w[0].isalnum())
    return "".join(text.lower().split()), frozenset(words), numbers, operators


def similarity(left, right):
    union = left | right
    return len(left & right) / len(union) if union else 0.


def reference_features(steps, solution):
    ref = [signature(x) for x in solution.splitlines() if x.strip()]
    assert ref
    values = []
    for j, text in enumerate(steps):
        current = signature(text)
        each = [[float(current[0] == line[0]), *[similarity(current[k], line[k]) for k in (1, 2, 3)]]
                for line in ref]
        aligned = each[j] if j < len(each) else [0.] * 4
        best = max(each, key=lambda scores: (scores[1], scores[2], scores[0]))
        values.append(aligned + best)
    return np.asarray(values, dtype=np.float32)


def group_folds(public):
    questions = {r["group"]: r["question"] for r in public}
    parent = {g: g for g in questions}

    def find(g):
        while g != parent[g]:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    postings = defaultdict(list)
    sizes = {}
    edges = []
    for g, question in sorted(questions.items()):
        words = ["NUM" if v.isdigit() else v for v in re.findall(r"[a-z]+|[0-9]+", question.casefold())]
        terms = set(zip(words, words[1:], words[2:])) or {("short", re.sub(r"\d+", "NUM", question.casefold()))}
        counts = Counter(prev for term in terms for prev in postings[term])
        for other, count in counts.items():
            if 100 * count >= 45 * (len(terms) + sizes[other] - count):
                ra, rb = find(g), find(other)
                parent[max(ra, rb)] = min(ra, rb)
                edges.append((g, other))
        for term in terms:
            postings[term].append(g)
        sizes[g] = len(terms)
    roots = {g: find(g) for g in questions}
    fold = {v: i % 5 for i, v in enumerate(sorted(set(roots.values())))}
    return {g: fold[v] for g, v in roots.items()}, edges


def different_reference(groups, references):
    order = sorted(set(groups), key=lambda g: (len(references[g].split()), g))
    # A cyclic derangement within nearby lengths. Duplicate reference texts cannot be donors.
    donors = {}
    i = 0
    while i < len(order):
        n = 3 if len(order) - i == 3 else 2
        block = order[i:i+n]
        donors.update(zip(block, block[1:] + block[:1], strict=True))
        i += n
    if any(references[g] == references[h] for g, h in donors.items()):
        for shift in range(1, len(order)):
            other = order[shift:] + order[:shift]
            if all(references[g] != references[h] for g, h in zip(order, other, strict=True)):
                donors = dict(zip(order, other, strict=True))
                break
    assert set(donors) == set(donors.values()) and all(g != h and references[g] != references[h] for g,h in donors.items())
    return donors


def load_training(pack, folder):
    meta = read(pack/"manifest.json")
    for name in ("public", "labels", "teacher"):
        assert meta["outputs"][name] == sha(pack/(name+".json"))
    public, cache, feature_receipt = bundle(folder, pack/"public.json")
    assert all(set(x) == {"hidden", "raw"} for x in cache.values())
    labels = {r["case"]: r for r in read(pack/"labels.json")}
    private = {r["case"]: r["reference"] for r in read(pack/"teacher.json")}
    assert {r["case"] for r in public} == set(labels) == set(private)
    ref, targets = {}, []
    for r in public:
        case, g = r["case"], r["group"]
        if g in ref:
            assert private[case] == ref[g]
        ref[g] = private[case]
        n = len(r["steps"])
        lab = labels[case]
        y = lab["gold_step"]
        assert lab["group"] == g and 0 <= y <= n
        expected = [1 if y == 0 or i < y else 0 if i == y else None for i in range(1, n+1)]
        assert lab["supervision"] == expected
        targets.append(np.array([-1 if v is None else v for v in expected], dtype=np.float32))
    return public, cache, ref, targets, feature_receipt


def fit(x, y, weights, limit):
    # Sum the per-trajectory mean losses; C=1 corresponds to a unit L2 penalty.
    def loss_grad(params):
        w = params[:-1].astype(np.float32)
        z = x @ w + params[-1]
        err = (weights * (expit(z) - y)).astype(np.float32)
        loss = np.sum(weights * np.logaddexp(0, (1-2*y)*z), dtype=np.float64) + .5 * np.dot(w,w)
        return float(loss), np.r_[x.T @ err + w, err.sum(dtype=np.float64)].astype(np.float64)
    zero = np.zeros(x.shape[1]+1)
    loss0, grad0 = loss_grad(zero)
    result = minimize(loss_grad, zero, jac=True, method="L-BFGS-B", options={"maxiter":limit, "ftol":1.e-8,"gtol":1.e-4})
    assert result.success or (result.status == 1 and result.nit == limit)
    assert result.nit > 0 and result.fun < loss0 and np.linalg.norm(result.x) > 0
    return result.x, dict(updates=int(result.nit), initial_loss=loss0, final_loss=float(result.fun),
                          start_grad=float(np.linalg.norm(grad0)), final_grad=float(np.linalg.norm(result.jac)),
                          change=float(np.linalg.norm(result.x)), termination=result.message)


def run(args):
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(2)
    public, cache, ref, targets, receipt = load_training(args.pack, args.features)
    folds, edges = group_folds(public)
    groups = np.array([r["group"] for r in public])
    if args.short:
        selected = set(g for f in range(5) for g in sorted(k for k,v in folds.items() if v == f)[:4])
        ix = [i for i,g in enumerate(groups) if g in selected]
        public, targets, groups = [public[i] for i in ix], [targets[i] for i in ix], groups[ix]
    bound = dict(features=receipt["feature_sha256"], public=sha(args.pack/"public.json"),labels=sha(args.pack/"labels.json"),
                 references=sha(args.pack/"teacher.json"),engine=sha(Path(__file__)))
    if not args.short:
        assert read(args.short_receipt)["bound"] == bound and read(args.short_receipt)["short"]
    sizes = [len(r["steps"]) for r in public]
    splits = np.cumsum([0, *sizes])
    row_ids = np.repeat(np.arange(len(public)), sizes)
    y = np.concatenate(targets)
    w_case = np.repeat([1/(v>=0).sum() for v in targets], sizes).astype(np.float32)
    h = torch.cat([cache[r["case"]]["hidden"].float() for r in public])
    raw = torch.cat([cache[r["case"]]["raw"] for r in public])
    x = np.column_stack((raw.numpy(), (4*torch.nn.functional.normalize(h, dim=1)).numpy()))
    true_ref = np.concatenate([reference_features(r["steps"],ref[r["group"]]) for r in public])
    logits = {mode:np.full(len(y),np.nan,dtype=np.float32) for mode in MODES}
    heads, audit, donor_records = {}, [], {}
    for f in range(5):
        valid = np.array([folds[g]==f for g in groups])
        j_train = (~valid[row_ids]) & (y>=0)
        j_valid = valid[row_ids]
        source = {**different_reference(groups[valid],ref), **different_reference(groups[~valid],ref)}
        donor_records[str(f)] = source
        fake = np.concatenate([reference_features(r["steps"],ref[source[r["group"]]]) for r in public])
        for name, aux in (("public",None),("matched",true_ref),("shuffled",fake)):
            features = x if aux is None else np.column_stack((x,aux))
            p, info = fit(features[j_train], y[j_train], w_case[j_train], 2 if args.short else 100)
            pred = features[j_valid] @ p[:-1].astype(np.float32) + p[-1]
            logits[name][j_valid] = pred
            heads[f"{f}_{name}"] = p
            audit.append(dict(fold=f,mode=name,train_cases=int((~valid).sum()),valid_cases=int(valid.sum()),
                              train_known_steps=int(j_train.sum()),**info))
    cache_out, diagnostic = {}, {}
    for name,z in logits.items():
        assert np.isfinite(z).all()
        errors, correct, eh, ch = 0, 0, 0, 0
        for i,r in enumerate(public):
            part = z[splits[i]:splits[i+1]]
            cache_out.setdefault(r["case"],{})[name] = torch.from_numpy(part.copy())
            wrong = np.flatnonzero(targets[i]==0)
            pred = np.flatnonzero(part<0)
            if len(wrong):
                errors+=1
                eh+=int(bool(len(pred)) and pred[0]==wrong[0])
            else:
                correct+=1
                ch+=int(not len(pred))
        mask=y>=0
        diagnostic[name]=dict(first_error_hits=eh,error_n=errors,all_correct_hits=ch,correct_n=correct,
              weighted_brier=float(np.average((expit(z[mask])-y[mask])**2,weights=w_case[mask])))
    torch.save(cache_out,args.out/"oof_logits.pt")
    np.savez(args.out/"heads.npz",**heads)
    write(args.out/"folds.json",folds)
    write(args.out/"donors.json",donor_records)
    write(args.out/"optimization.json",audit)
    write(args.out/"receipt.json",dict(bound=bound,short=args.short,n=len(public),neardup_edges=len(edges),
        n_known=int((y>=0).sum()),n_unknown=int((y<0).sum()),teacher_cache=sha(args.out/"oof_logits.pt"),
        heads=sha(args.out/"heads.npz"),diagnostic=diagnostic))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("pack","features","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--short",action="store_true")
    parser.add_argument("--short-receipt",type=Path)
    with threadpool_limits(limits=4):
        run(parser.parse_args())
