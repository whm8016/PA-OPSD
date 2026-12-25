"""Run as a module from D:/OPSD. No network, no teacher, no sealed split."""

import argparse
import hashlib
import json
import shutil
import sys
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from . import features as feat
from . import learn
from .learn import LABELS

root = Path("outputs/pa_opsd")
src = root / "gold_evidence_first/inputs_v1"
release = root / "student_state_research/20261218_r1/handoff03/release"


def read(p):
    with p.open(encoding="utf8") as f:
        for s in f:
            yield json.loads(s)


def write(p, obj):
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )


def lines(p, rows):
    with p.open("x", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source(name):
    m = json.loads((src / "manifest.json").read_text(encoding="utf8"))
    p = src / (name + ".jsonl")
    assert sha(p) == m["files"][p.name]
    return read(p)


def truth(r):
    t = r["target"] if "target" in r else json.loads(r["messages"][2]["content"])
    assert [x["id"] for x in t["memory"]] == ["Q1", "Q2", "Q3"]
    return t["diagnosis"], [x["answer"] for x in t["memory"]]


def prep(out, short):
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf8"))
    items = {r["question_id"]: r for r in read(release / "items.jsonl")}
    meta = []
    signals = []
    inputs = []
    teachers = []
    modes = []
    history = []
    spec = (
        [("sft_memory_first", "sft")]
        if short
        else [("sft_memory_first", "sft"), ("stage2", "stage2"), ("dev_prompts", "dev")]
    )
    states = read(release / "states.jsonl")
    for name, split in spec:
        for i, row in enumerate(source(name)):
            if short and i >= 64:
                break
            key = row["sample_id"]
            assert key == manifest["ids"][split][i]
            h, c, qs = feat.unpack(row["messages"][1]["content"])
            e = h + [c]
            state = next(states)
            assert (key, c["qid"], c["date"]) == (
                state["sample_id"],
                state["current_question_id"],
                datetime.fromisoformat(state["cutoff"]),
            )
            n = sum(v["date"] < c["date"] for v in h)
            assert n == state["prefix_size"] == len(state["evidence"]) and n > 0
            for pos, (v, b) in enumerate(zip(h[:n], state["evidence"], strict=True)):
                assert (v["qid"], v["date"], v["ok"], pos) == (
                    b["q"],
                    datetime.fromisoformat(b["t"]),
                    b["correct"],
                    b["pos"] - 1,
                )
            x = feat.comparison(h, c, items)
            mx = np.stack([feat.query(q, e) for q in qs])
            meta.append(
                {
                    "id": key,
                    "split": split,
                    "qid": c["qid"],
                    "cluster": items[c["qid"]]["cluster"],
                    "n": n,
                    "math": bool(items[c["qid"]]["math"]),
                    "qs": qs,
                }
            )
            signals.append((x, feat.summary(h, c), feat.summary(h[:n], c)))
            inputs.append(mx)
            # Keep only the facts needed for the answer decoder
            history.append(
                [
                    {k: v[k] for k in ("qid", "date", "result", "body", "concepts")}
                    for v in e
                ]
            )
            if split == "sft":
                d, g = truth(row)
                y, s, types = learn.weak(mx[:2], qs, e, g)
                teachers.append((LABELS.index(d), y, s))
                modes.extend(types)
    assert (
        len({r["id"].split("||")[0] for r in meta})
        == len(meta)
        == (64 if short else 700)
    )
    lines(out / "samples.jsonl", meta)
    for key in ["cluster", "qid"]:
        tr = {r[key] for r in meta if r["split"] == "sft"}
        overlap = tr & {r[key] for r in meta if r["split"] != "sft"}
        print(key, "overlap", len(overlap), flush=True)
        if key == "qid":
            assert not overlap
    y, labels, sup = map(np.array, zip(*teachers))
    x, p, s = map(np.array, zip(*signals))
    mx = np.array(inputs)
    n = len(y)
    lines(
        out / "weak.jsonl",
        [
            {
                "id": r["id"],
                "target": int(y[i]),
                "mask": sup[i].tolist(),
                "positions": [(np.flatnonzero(a) + 1).tolist() for a in labels[i]],
            }
            for i, r in enumerate(meta[:n])
        ],
    )
    write(
        out / "coverage.json",
        {
            "weak": sup.sum(0).tolist(),
            "modes": Counter(k for q, k in modes),
            "train": n,
            "splits": {
                split: {
                    "math": sum(r["math"] for r in meta if r["split"] == split),
                    "ties": sum(199 - r["n"] for r in meta if r["split"] == split),
                    "strict": sum(r["n"] == 199 for r in meta if r["split"] == split),
                }
                for _, split in spec
            },
        },
    )
    return meta, history, x, p, s, mx, y, labels, sup, modes


def execute(out, short, seeds, steps):
    meta, history, x, p, s, mx, y, labels, sup, modes = prep(out, short)
    n = len(y)
    gs = np.array([r["qid"] for r in meta])
    valid = np.arange(199)[None, :] < np.array([r["n"] for r in meta])[:, None]
    mem = tuple(torch.from_numpy(a.copy()) for a in [mx[:n, :2], labels, sup])
    policy = learn.intent(modes)
    joblib.dump(policy, out / "intent.joblib")
    qs = [q for row in meta for q in row["qs"]]
    types = policy.predict(qs).reshape(-1, 3)
    diagnostics = {}
    audit = {}
    mp = []
    separate = []
    # identical seeds, epochs and denominator, independent classifiers per visibility
    for view, stats, mask in [("prefix", p, np.ones_like(valid)), ("strict", s, valid)]:
        z = (stats - stats[:n].mean(0)) / stats[:n].std(0).clip(min=0.05)
        np.savez(
            out / f"{view}_scale.npz",
            mean=stats[:n].mean(0),
            scale=stats[:n].std(0).clip(min=0.05),
        )
        for arm in ["item", "stats", "behavior", "math", "contrast", "joint"]:
            a = x.copy()
            b = z.copy()
            if arm in ("stats", "item"):
                a[:] = 0
            if arm == "item":
                b[:, :13] = 0
            if arm == "behavior":
                a[:, :, 18:] = 0
            t = tuple(torch.from_numpy(v) for v in (b, a, mask))
            scores = []
            name = view + "_" + arm
            for seed in seeds:
                model, report = learn.train(
                    seed,
                    steps,
                    tuple(v[:n] for v in t),
                    y,
                    gs[:n],
                    mem if arm == "joint" else None,
                    0.25 if arm in ("contrast", "joint") else 0,
                )
                audit[f"{name}_{seed}"] = report
                file = out / f"{name}_{seed}.pt"
                torch.save(model.state_dict(), file)
                with torch.no_grad():
                    logits = model(*t)
                    assert torch.isfinite(logits).all()
                    model.load_state_dict(torch.load(file, weights_only=True))
                    assert torch.equal(model(*t), logits)
                    scores.append(logits.softmax(1).numpy())
                    if arm == "joint":
                        if view == "strict":
                            mp.append(
                                model.memory(torch.from_numpy(mx)).sigmoid().numpy()
                            )
                        # Intervene on all invalid events, without changing membership
                        u = t[1].clone()
                        u[~t[2]] = 100
                        assert torch.equal(logits, model(t[0], u, t[2]))
                        assert torch.allclose(
                            logits, model(t[0], t[1].flip(1), t[2].flip(1)), atol=1e-5
                        )
            diagnostics[name] = np.mean(scores, axis=0)
            print(name, "completed", flush=True)
    # Independent event matcher shares the same initialisation and weak labels but no diagnosis loss.
    for seed in seeds:
        model, report = learn.memory_only(seed, steps, mem)
        torch.save(model.shared.state_dict(), out / f"memory_only_{seed}.pt")
        audit[f"memory_only_{seed}"] = report
        with torch.no_grad():
            separate.append(model.memory(torch.from_numpy(mx)).sigmoid().numpy())
    write(out / "updates.json", audit)

    def decode(w, e, mode):
        if mode in ("both", "count", "list", "outcomes"):
            ix = np.flatnonzero(w >= 0.5)
        else:
            ix = np.array([np.argmax(w)]) if mode != "unknown" else np.array([], int)
        ans = (
            feat.render(mode, [e[i] for i in ix])
            if len(ix) or mode != "count"
            else "0道"
        )
        return {
            "answer": ans,
            "mode": mode,
            "positions": (ix + 1).tolist(),
            "top": int(w.argmax() + 1),
        }

    predictions = []
    matchers = {"joint": np.mean(mp, axis=0), "separate": np.mean(separate, axis=0)}
    np.savez_compressed(out / "scores.npz", **diagnostics, **matchers)
    for i in range(0 if short else n, len(meta)):
        row = meta[i]
        predictions.append(
            dict(
                **row,
                diagnosis={
                    name: LABELS[int(probs[i].argmax())]
                    for name, probs in diagnostics.items()
                },
                memory={
                    k: [
                        decode(w, history[i], mode)
                        for w, mode in zip(mat[i], types[i], strict=True)
                    ]
                    for k, mat in matchers.items()
                },
            )
        )
    lines(out / "predictions.jsonl", predictions)
    if short:
        assert len(predictions) == 64 and all(
            len(p["memory"]["joint"]) == 3 for p in predictions
        )
        print(
            "training-only smoke",
            sum(
                LABELS.index(r["diagnosis"]["strict_joint"]) == y[i]
                for i, r in enumerate(predictions)
            ),
            flush=True,
        )
    return sha(out / "predictions.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    status = out / "status"
    status.write_text("running")
    try:
        for p in Path(__file__).parent.glob("*.py"):
            shutil.copy2(p, out / p.name)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        seeds = [42] if args.short else [42, 137, 2026]
        steps = 1 if args.short else 60
        write(
            out / "config.json",
            {
                "seeds": seeds,
                "steps": steps,
                "device": "cpu",
                "torch": torch.__version__,
                "sklearn": sklearn.__version__,
                "cmd": sys.argv,
                "api": 0,
                "supervision": LABELS,
                "primary": "strict_joint",
                "controls": "prefix, strict; same question rotation, item only, stats, behavior, math, contrast, independent memory",
                "inputs": {
                    str(p): sha(p)
                    for p in [
                        src / "manifest.json",
                        release / "items.jsonl",
                        release / "states.jsonl",
                    ]
                },
            },
        )
        with threadpool_limits(limits=1, user_api="blas"):
            digest = execute(out, args.short, seeds, steps)
        write(out / "receipt.json", {"digest": digest})
        status.write_text("complete")
    except Exception:
        status.write_text("failed")
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise


if __name__ == "__main__":
    main()
