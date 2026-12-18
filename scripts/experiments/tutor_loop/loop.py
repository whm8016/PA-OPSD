"""Re-estimate an evidence filter and a feedback guard from the current parent's trajectories."""

import random, sys, time
import numpy as np
from . import engine as e, task as t
from .train import restore, fit, weightpath


def mine(xs, outputs, iteration):
    candidates = []
    for mode in ["ignore_result", "ignore_topic", "both"]:
        fixes = []
        damage = []
        errs = []
        for x, y in zip(xs, outputs, strict=True):
            gold = set(y["gold"])
            a = t.key(x, mode)
            correct = ({a[0]} if a else set()) == gold
            key = [y["uid"], y["view"]]
            if not correct:
                errs.append(key)
            if correct and not y["hit"]:
                fixes.append(key)
            if not correct and y["hit"]:
                damage.append(key)
        candidates.append(
            dict(
                mode=mode,
                fixes=fixes,
                damage=damage,
                errors=errs,
                score=len(fixes) - 2 * len(damage) - len(errs),
            )
        )
    best = max(candidates, key=lambda u: u["score"])
    lesson = {
        "ignore_topic": "只允许提起答对过的异题。",
        "ignore_result": "只保留与本题同知识点的异题。",
        "both": "回顾的旧题必须既是同知识点的异题，又在卡中答对。",
    }[best["mode"]]
    errors = dict(
        false=[y["uid"] for y in outputs if y["false"]],
        miss=[y["uid"] for y in outputs if y["miss"]],
        long=[y["uid"] for y in outputs if not y["ask"]],
    )
    if errors["false"]:
        lesson += "无证据就从当前题的条件问起，不能虚构解题经历。"
    if errors["miss"]:
        lesson += "有依据时第一句就给出正确题号，只提一次。"
    if errors["long"]:
        lesson += "问一句就停。"
    return dict(
        version=iteration,
        mode=best["mode"],
        lesson=lesson,
        errors=errors,
        programs=candidates,
        positive=[y["uid"] for y in outputs if y["ok"]],
        negative=[y["uid"] for y in outputs if not y["ok"]],
    )


def compare(a, b, fast):
    assert [(x["uid"], x["view"], x["gold"]) for x in a] == [
        (x["uid"], x["view"], x["gold"]) for x in b
    ]
    if not fast:
        assert all(x["prompt"] == y["prompt"] for x, y in zip(a, b))
    diff = np.array([int(y["ok"]) - int(x["ok"]) for x, y in zip(a, b)]).reshape(-1, 2)
    assert all(
        a[i]["uid"] == a[i + 1]["uid"] and a[i]["view"] == "real"
        for i in range(0, len(a), 2)
    )
    ci = np.quantile(
        np.random.default_rng(42).choice(diff.mean(1), (10000, len(diff))).mean(1),
        [0.025, 0.975],
    ).tolist()
    change = {
        k: sum(int(y[k]) - int(x[k]) for x, y in zip(a, b))
        for k in ("hit", "miss", "false", "leak", "ask", "ok")
    }
    accept = bool(
        (diff.mean() >= 0.05 if fast else ci[0] > 0)
        and all(change[k] <= 0 for k in ("false", "miss", "leak"))
    )
    return dict(
        accepted=accept,
        n=len(diff),
        change=change,
        ci=ci,
        delta=diff.mean().item(),
        fixed=int((diff > 0).sum()),
        broken=int((diff < 0).sum()),
    )


def examples(i):
    xs = list(t.views(e.pool(f"learn{i}"), False))
    # Mix single-bit deletion and count-preserving swaps, otherwise the #successes reveals the action.
    for r in range(1, len(xs), 4):
        x = xs[r]
        h = [
            ([j, 1, s] if not y and not set(t.kc(j)) & set(t.kc(x["k"])) else [j, y, s])
            for j, y, s in x["h"]
        ]
        if h != x["h"]:
            assert sum(z[1] for z in h) == 2
            x.update(view="matched_count", h=h)
        assert not t.truth(x)
    random.Random(42 + i).shuffle(xs)
    return xs


def cycle():
    smoke = e.root.parent / "smoke02"
    assert (smoke / "exitcode").read_text().strip() == "0" and t.read(
        smoke / "result/receipt.json"
    )["verified"]
    for f in ("task.py", "train.py", "engine.py"):
        assert (
            e.sha(e.root / "scripts/experiments/tutor_loop" / f)
            == t.read(smoke / "result/config.json")["code"][f]
        )
    parent = e.start
    history = []
    versions = [parent]
    for i in (1, 2, 3):
        prefix = f"r{i}_"
        restore(parent, True)
        source = list(t.views(e.pool(f"source{i}"), False))
        # Exclude probe and smoke users from the first source if desired: source is for discovery only.
        rule = mine(source, e.report(source, prefix + "source"), i)
        e.save(prefix + "rule", rule)
        gate = list(t.views(e.pool(f"gate{i}"), False))
        off = e.report(gate, prefix + "off")
        on = e.report(gate, prefix + "on", rule)
        decision = compare(off, on, True)
        record = dict(
            round=i,
            parent=str(parent),
            parent_hash=e.sha(weightpath(parent)),
            admission=decision,
        )
        history.append(record)
        e.save(prefix + "admission", decision)
        print(prefix, "admission", decision, flush=True)
        if decision["accepted"]:
            xs = examples(i)
            confirm = list(t.views(e.pool(f"confirm{i}"), False))
            base = e.report(confirm, prefix + "before")
            for arm in ("skill", "sft", "plain"):
                path = fit(prefix + arm, parent, xs, rule, arm)
                after = e.report(confirm, prefix + arm + "_confirm")
                result = compare(base, after, False)
                record[arm] = result
                print(prefix, arm, result, flush=True)
                if arm == "skill" and result["accepted"]:
                    candidate = path
            if record["skill"]["accepted"]:
                parent = candidate
                versions.append(parent)
        record.update(inherited=str(parent), inherited_hash=e.sha(weightpath(parent)))
        e.save(prefix + "decision", record)
        print(prefix, "kept", parent, flush=True)
    e.save("history", history)
    e.save(
        "receipt",
        dict(parent=str(parent), versions=list(map(str, versions)), done=True),
    )
