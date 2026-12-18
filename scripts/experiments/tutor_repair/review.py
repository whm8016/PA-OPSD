"""Reconstruct allocation, stored targets, gradients, frozen teacher and student changes locally."""

import math, random
from .task import *


def recompute(examples, ss):
    import numpy as np

    assert 8 * len(ss) == len(examples)
    for i, s in enumerate(ss):
        assert s["lr"] == 2e-5 and s["batch"] == i and s["grad_norm"] > 0
        targets = np.array(s["targets"])
        mask = targets != -100
        assert all(
            list(t[t != -100]) == x["target"]
            for t, x in zip(targets, examples[i * 8 : i * 8 + 8], strict=True)
        )
        ce = np.array(s["ce"])
        assert np.all(ce[~mask] == 0) and np.all(np.array(s["direct"])[~mask] == 0)
        assert abs((ce.sum(1) / mask.sum(1)).mean() - s["loss"]) < 1e-5
        grad = ((np.exp(-ce) - 1) / (mask.sum(1)[:, None] * 8))[mask]
        assert np.max(np.abs(grad - s["target_grad"])) < 1e-6
        assert s["max_grad_diff"] < 1e-6
        assert s["single_max_delta"] is None if i else 0 <= s["single_max_delta"] < 2.5


def audit_update(o, root, tag, k, arm, pairs, sources, start):
    import torch
    from safetensors.torch import load_file

    rec = read(root / (tag + "_receipt.json"))
    end = root / tag / "adapter_model.safetensors"
    assert rec["sha"] == digest(end) and rec["parent"] == digest(start)
    assert rec["reload"] and rec["snapshot_equal"] and rec["updated"] == 196
    initial = load_file(str(start))
    trained = load_file(str(end))
    assert len(initial) == 392 and initial.keys() == trained.keys()
    assert all(not torch.equal(initial[x], trained[x]) for x in initial)
    total = 0
    for x in trained:
        if "lora_A" not in x:
            continue
        y = x.replace("lora_A", "lora_B")
        a = torch.cat([trained[x], initial[x]], dim=0).double()
        b = torch.cat([trained[y], -initial[y]], dim=1).double()
        total += 4 * ((b.T @ b) * (a @ a.T)).sum().item()
    assert abs(math.sqrt(total) - rec["l2"]) < 1e-5 and rec["logit_delta"] > 0
    ex = read(root / (tag + "_examples.json"))
    ss = rows(root / (tag + "_steps.jsonl"))
    assert len(ss) == rec["steps"] == (1 if not k else 6)
    recompute(ex, ss)
    pool = read(root / (tag + "_pool.json"))
    order = []
    for i, pair in enumerate(pairs):
        z = rank(pair, [r["content"] for r in sources[2 * i : 2 * i + 2]])
        if z:
            order.append(i)
    # A character boundary may split a tokenizer unit and cannot be reused for training.
    valid = {item["idx"] for item in pool}
    assert valid <= set(order) and len(pool) == len(valid)
    order = [j for j in order if j in valid]
    random.Random(1216 + k).shuffle(order)
    priorities = {x["idx"]: x["priority"] for x in pool}
    if arm != "random":
        order.sort(key=lambda i: -priorities[i])
    assert order == [i["idx"] for i in pool]
    for j, e in enumerate(ex):
        a = pool[j // 2]
        i = a["idx"]
        pair = pairs[i]
        z = rank(pair, [r["content"] for r in sources[2 * i : 2 * i + 2]])
        assert all(z[t] == a[t] for t in z)
        r = sources[2 * i + j % 2]
        assert e["view"] == j % 2 and e["id"] == r["id"] == pair[j % 2]["id"]
        assert (
            e["prompt"] == r["prompt"]
            and e["prefix"] == r["tokens"][: len(e["prefix"])]
        )
        # Qwen2.5 encodes ASCII digits individually (token 15 + digit), ']' as 60.
        expected = [15 + int(t) for t in e["label"]] + [60]
        assert e["target"] == expected and e["label"] in facts(pair[0])[1]
        assert e["label"] == (
            next(q(t) for t in split(pair[0])[1][H] if q(t) in facts(pair[0])[1])
            if arm == "rule"
            else z["target"]
        )
        pos = len(e["prefix"])
        assert r["tokens"][pos : pos + len(z["answers"][j % 2])] == [
            15 + int(t) for t in z["answers"][j % 2]
        ]
    return dict(
        tag=tag,
        hash=rec["sha"],
        l2=rec["l2"],
        steps=len(ss),
        grad_min=rec["min_grad"],
        tokens=rec["tokens"],
        filtered=len(order),
        lost_boundary=len(
            set(
                i
                for i, p in enumerate(pairs)
                if rank(p, [r["content"] for r in sources[i * 2 : i * 2 + 2]])
            )
            - valid
        ),
    )


def verify(o, stage):
    import torch

    torch.set_num_threads(1)
    root = o / stage / "result"
    panel = o / "panel02"
    src = Path(__file__).parent
    assert int((root.parent / "exitcode").read_text()) == 0
    cfg = read(root / "config.json")
    assert cfg["code"] == [digest(src / f) for f in ("runner.py", "task.py")]
    assert cfg["input"] == digest(panel / "manifest.json") and cfg["plan"] == digest(
        o / "预注册.md"
    )
    for f, h in read(panel / "manifest.json")["files"].items():
        assert digest(panel / f) == h
    model = o.parent / "grounded_opd_bupt_20261215_r1/uniform"
    parent = model / "adapter/adapter_model.safetensors"
    assert digest(parent) == cfg["parent"]
    done = read(root / "done.json")
    checks = []
    preds = {}
    if stage == "smoke02":
        checks.append(
            audit_update(
                o,
                root,
                "live0",
                0,
                "live",
                rows(panel / "smoke.jsonl"),
                rows(root / "source.jsonl"),
                parent,
            )
        )
        ref = rows(model / "generate/responses.jsonl")[:4]
        target = rows(o.parent / "gold_evidence_first/inputs_v1/dev_references.jsonl")[
            :4
        ]
        for name in ("initial", "student"):
            rr = rows(root / (name + ".jsonl"))
            for a, b, t in zip(rr, ref, target, strict=True):
                assert (
                    a["id"] == b["id"] == t["sample_id"] and a["prompt"] == b["prompt"]
                )
                assert a["content"] and a["prediction"] == b["prediction"]
                if name == "initial":
                    assert a["tokens"] == b["tokens"]
            preds[name] = dict(
                n=len(rr),
                diagnosis_offline=sum(
                    a["prediction"] == t["target"]["diagnosis"]
                    for a, t in zip(rr, target)
                ),
            )
    if stage == "fit01":
        paths = {a: parent for a in ["live", "fixed", "random", "rule"]}
        assert len(done) == 12 and done == rows(root / "history.jsonl")
        for ev in done:
            a, k = ev["arm"], ev["k"]
            tag = ev.get("reuse", a + str(k))
            if "reuse" not in ev:
                qs = rows(panel / f"learn{k}.jsonl")
                source = (
                    f"live{k}_source" if a == "live" and k > 1 else f"fixed{k}_source"
                )
                u = audit_update(
                    o, root, tag, k, a, qs, rows(root / (source + ".jsonl")), paths[a]
                )
                checks.append(u)
            paths[a] = root / tag / "adapter_model.safetensors"
            assert digest(paths[a]) == ev["sha"]
            for s, n in [("before", ev["before_source"]), ("after", tag)]:
                gs = rows(root / (n + "_" + s + ".jsonl"))
                assert len(gs) == 32
                good = [
                    status(r, x["content"])
                    for r, x in zip(
                        [x for z in rows(panel / f"check{k}.jsonl") for x in z],
                        gs,
                        strict=True,
                    )
                ]
                assert (
                    sum(x["hit"] and y["hit"] for x, y in zip(good[::2], good[1::2]))
                    == ev[s]["both"]
                )
            pre, post = ev["before"], ev["after"]
            assert ev["pass_gate"] == (
                post["both"] >= pre["both"]
                and post["A"] >= pre["A"] - 1
                and post["outside"] <= pre["outside"] + 1
            )
        assert len(checks) == 11 and sum(a["steps"] for a in checks) == 66
    if stage == "read01":
        dev = rows(panel / "dev.jsonl")
        for arm in ["start", "live", "fixed", "random", "rule"]:
            h = digest(
                parent
                if arm == "start"
                else o / "fit01/result" / (arm + "3") / "adapter_model.safetensors"
            )
            assert h == read(root / (arm + ".json"))["sha"]
            for view in "ATB":
                rr = rows(root / (arm + "_" + view + ".jsonl"))
                if arm == "start":
                    preds[view] = [x["prompt"] for x in rr]
                assert len(rr) == 140 and [x["prompt"] for x in rr] == preds[view]
                for x, r in zip(rr, dev, strict=True):
                    assert (
                        x["id"] == r[view]["id"]
                        and x["prediction"] == r[view]["prediction"]
                        and len(x["tokens"]) <= 192
                    )
                    assert all(
                        x[t] == v for t, v in status(r[view], x["content"]).items()
                    )
        assert preds["A"] == [
            x["prompt"] for x in rows(model / "generate/responses.jsonl")
        ]
        preds = {v: len(p) for v, p in preds.items()}
    result = dict(
        ok=True,
        checks=checks,
        predictions=preds,
        archive=digest(o / (stage + ".tar")),
        api=0,
    )
    write(root.parent / "verified.json", result)
    return result
