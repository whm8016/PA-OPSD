"""Frozen 0.5B with a trainable three-action residual readout. Not a 7B LoRA."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from aggregate import clustered, read
from local_features import expected, panel
from prepare import digest
from program import execute
from torch.nn import functional as F
from verified_targets import targets_for

SEEDS = (42, 314, 2718)
ARMS = (
    "uniform",
    "repair",
    "sft",
    "uniformBalanced",
    "repairBalanced",
    "sftBalanced",
    "repairWeak",
    "sftWeak",
)


def get(folder, name, manifest, smoke=False):
    rows, _, reference, key, data = panel(name)
    x = read(folder / (name + "_inputs.json"))
    trac = read(folder / (name + "_result.json"))
    blob = folder / (name + ".pt")
    assert trac["direct_check"] and trac["sha"] == digest(blob)
    assert x["data"] == digest(data) and x["reference"] == digest(reference)
    ref = read(reference)
    if smoke:
        rows, ref = rows[:6], ref[:6]
    assert x["ids"] == [r["id"] for r in rows] == [r["id"] for r in ref]
    assert x["tokens"] == [r[key] for r in ref]
    assert all(t[-3:] == [151644, 77091, 198] for t in x["tokens"])
    assert [r["g"] for r in ref] == [r["g"] for r in rows]
    features = torch.load(blob, weights_only=True, map_location="cpu").double()
    assert features.shape == (len(rows), 900) and torch.isfinite(features).all()
    z = None
    if key == "public":
        assert all(execute(r, [True, "latest", 2])[0] == r["g"] for r in rows)
        z = torch.tensor([a["teacher"] for a in ref], dtype=torch.float64)
        assert torch.allclose(
            torch.tensor([a["target"] for a in ref], dtype=z.dtype),
            z.softmax(1),
            atol=1e-6,
        )
    for f in (blob, data, reference, folder / (name + "_inputs.json")):
        manifest[str(f)] = digest(f)
    return {
        "x": F.normalize(features[:, :896], dim=1),
        "base": features[:, 896:899],
        "y": torch.tensor([r["g"] for r in rows]),
        "rows": rows,
        "teacher": z,
    }


def logits(w, p, idx=slice(None)):
    return p["base"][idx] + p["x"][idx] @ w.T


def focus(w, p):
    y = p["y"]
    a = logits(w.detach(), p).argmax(1)
    cm = torch.bincount(3 * y + a, minlength=9).reshape(3, 3)
    assert (cm.sum(1) > 0).all()
    return int((cm.diag() / cm.sum(1)).argmin()), cm.tolist()


def fit(data, mode, seed, smoke):
    w = torch.zeros(3, 896, dtype=torch.float64, requires_grad=True)
    steps = []
    history = []
    for i in range(1, 2 if smoke else 4):
        p = data[f"learn{i}"]
        arm = mode.removesuffix("Weak")
        q = targets_for(p["teacher"], p["y"], arm)
        assert not q.requires_grad
        if smoke:
            weakest, cm = 2, None
        else:
            weakest, cm = focus(w, data[f"source{i}"])
        category = (
            weakest if mode.endswith("Weak") else 2 if mode.endswith("Balanced") else -1
        )
        history.append(
            {
                "choice": category,
                "weakest": weakest,
                "source_cm": cm,
                "parent": w.detach().clone(),
            }
        )
        opt = torch.optim.AdamW([w], lr=0.01, weight_decay=0.0)
        order = list(range(len(q) // 6))
        random.Random(seed + i).shuffle(order)
        for k in order:
            sl = slice(k * 6, k * 6 + 6)
            y = p["y"][sl]
            assert len(torch.unique(y)) == 3 and int((y == 2).sum()) == 1
            weights = 1.0 + 1.5 * (y == category).double()
            weights = weights / weights.sum()
            opt.zero_grad(set_to_none=True)
            s = logits(w, p, sl)
            s.retain_grad()
            kl = F.kl_div(s.log_softmax(1), q[sl], reduction="none").sum(-1)
            loss = weights @ kl
            loss.backward()
            g = (s.detach().softmax(1) - q[sl]) * weights[:, None]
            err = max(
                (g - s.grad).abs().max().item(),
                (g.T @ p["x"][sl] - w.grad).abs().max().item(),
            )
            norm = w.grad.norm().item()
            assert err < 1e-10 and norm > 0 and torch.isfinite(w.grad).all()
            before = w.detach().clone()
            opt.step()
            change = (w.detach() - before).norm().item()
            assert change > 0
            steps.append(
                {
                    "round": i,
                    "uid": p["rows"][k * 6]["uid"],
                    "index": k,
                    "loss": loss.item(),
                    "lr": opt.param_groups[0]["lr"],
                    "grad": norm,
                    "change": change,
                    "error": err,
                    "student": s.detach().tolist(),
                    "target": q[sl].tolist(),
                    "weights": weights.tolist(),
                    "direct": s.grad.tolist(),
                }
            )
        history[-1]["child"] = w.detach().clone()
    return w.detach(), steps, history


def evaluate(w, p, group):
    z = logits(w, p)
    a = z.argmax(1)
    y = p["y"]
    ok = (a == y).numpy()
    cm = torch.bincount(3 * y + a, minlength=9).reshape(3, 3)
    unit = ok.reshape(-1, 6).all(1) if group else ok
    tab = {
        "hit": int(unit.sum()),
        "n": len(unit),
        "cm": cm.tolist(),
        "no_record": int(cm[2, 2]),
        "false_reject": int(cm[:2, 2].sum()),
    }
    values = [
        {"id": x["id"], "g": x["g"], "a": int(b), "z": u}
        for x, b, u in zip(p["rows"], a, z.tolist(), strict=True)
    ]
    return tab, values, unit


def main(folder, out, smoke, center=False, standalone=False):
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)

    def save(k, x):
        (out / (k + ".json")).write_text(
            json.dumps(x, ensure_ascii=False, indent=1), encoding="utf8"
        )

    conf = read(folder / "config.json")
    assert expected in conf["files"].values() and conf["smoke"] == smoke
    assert read(folder / "complete.json")["frozen"]
    config = {
        "features": str(folder),
        "base_sha": expected,
        "smoke": smoke,
        "seeds": SEEDS[:1] if smoke else SEEDS,
        "modes": ARMS,
        "lr": 0.01,
        "batch": 6,
        "init": "zero residual",
        "center_learn1": center,
        "standalone": standalone,
        "api": 0,
        "backbone_changes": 0,
        "code": {
            f: digest(Path(__file__).with_name(f))
            for f in ["local_head.py", "local_features.py", "verified_targets.py"]
        },
    }
    save("config", config)
    files = {}
    tests = ["external01"] if smoke else ["external01", "fresh01", "final"]
    names = (
        ["learn1"]
        if smoke
        else [f"{k}{i}" for k in ["learn", "source", "confirm"] for i in range(1, 4)]
    )
    data = {n: get(folder, n, files, smoke) for n in names + tests}
    if center:
        mu = data["learn1"]["x"].mean(0)
        torch.save(mu, out / "center.pt")
        for p in data.values():
            p["x"] = F.normalize(p["x"] - mu, dim=1)
    if standalone:
        for p in data.values():
            p["base"] = torch.zeros_like(p["base"])
    users = set()
    for p in data.values():
        s = {r["uid"] for r in p["rows"]}
        assert not s.intersection(users)
        users.update(s)
    save("manifest", {"files": files, "uids": sorted(users)})
    table = {}
    hits = {}
    for tag in ["base", *(a + str(k) for k in config["seeds"] for a in ARMS)]:
        if tag == "base":
            w = torch.zeros(3, 896, dtype=torch.float64)
        else:
            mode = tag.rstrip("0123456789")
            w, steps, history = fit(data, mode, int(tag[len(mode) :]), smoke)
            report = []
            for j, rec in enumerate(history, 1):
                item = {k: v for k, v in rec.items() if k not in ("parent", "child")}
                if not smoke:
                    for side in ("parent", "child"):
                        item[side] = evaluate(
                            rec[side], data["confirm" + str(j)], True
                        )[0]
                report.append(item)
            save(tag + "_trace", {"steps": steps, "history": report})
            path = out / (tag + ".pt")
            torch.save(torch.stack([r["child"] for r in history]), path)
            assert torch.equal(torch.load(path, weights_only=True)[-1], w)
        table[tag] = {}
        for n in tests:
            stat, pred, ok = evaluate(w, data[n], n == "final")
            save(tag + "_" + n, pred)
            table[tag][n] = stat
            if tag != "base":
                hits.setdefault((mode, n), []).append(ok)
        print(tag, [v["hit"] for v in table[tag].values()], flush=True)
    save("results", table)
    contrast = {}
    for n in tests:
        xs = data[n]["rows"]
        c = [r["k"] for r in xs[::6]] if n == "final" else [r["skill"] for r in xs]
        for a, b in [
            ("repair", "uniform"),
            ("repair", "sft"),
            ("repairBalanced", "uniformBalanced"),
            ("repairBalanced", "sftBalanced"),
            ("repairBalanced", "repair"),
            ("sftBalanced", "sft"),
            ("repairWeak", "repairBalanced"),
            ("sftWeak", "sftBalanced"),
        ]:
            d = np.mean(hits[a, n], axis=0) - np.mean(hits[b, n], axis=0)
            contrast[f"{n}/{a}-{b}"] = clustered(d, c)
    save("paired", contrast)
    assert all(digest(Path(f)) == h for f, h in files.items())
    save(
        "status",
        {
            "complete": True,
            "unchanged": True,
            "steps_per_arm": len(steps),
            "arms": len(table) - 1,
        },
    )


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        "--smoke" in sys.argv,
        "--center" in sys.argv,
        "--standalone" in sys.argv,
    )
