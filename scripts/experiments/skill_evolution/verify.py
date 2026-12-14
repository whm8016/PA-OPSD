"""Recompute supervised position, objective derivatives and the deployment score on returned runs."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from cases import cases

root = Path("outputs/pa_opsd/skill_evolution_20261213_r1")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def soft(z):
    d = np.exp(z - z.max(axis=-1, keepdims=True))
    return d / d.sum(axis=-1, keepdims=True)


def check(name, i):
    here = root / name
    assert int((here / "exitcode").read_text()) == 0
    config = read(here / "config.json")
    assert config["alphabet"] == [32, 33, 34]
    assert config["modules"] == 392
    result = {}
    expected = {}
    for f in sorted(
        (here / ("data02" if name == "probe01" else "data03")).glob("*.json")
    ):
        if f.name == "manifest.json":
            continue
        for row in read(f):
            for x in cases(row):
                assert x["id"] not in expected
                expected[x["id"]] = x
    pub = {}
    for f in here.glob("*_steps.json"):
        tag = f.stem[:-6]
        st = read(f)
        targets = read(here / (tag + "_targets.json"))
        assert len(st["steps"]) == (1 if name.startswith("smoke") else 48)
        assert len(targets) == 6 * len(st["steps"])
        assert st["reloaded"] and st["teacher_same"] and st["effective"] > 0
        assert (
            st["child"]
            == hashlib.sha256(
                (here / tag / "adapter_model.safetensors").read_bytes()
            ).hexdigest()
        )
        rows = {}
        for t in targets:
            key = t["id"]
            assert t["g"] == expected[key]["g"]
            assert t["public"][-3:] == [151644, 77091, 198]
            assert pub.setdefault(key, t["public"]) == t["public"]
            rows.setdefault(key.split("_")[0], []).append(t)
        allgrad = []
        loss = []
        maxerr = 0
        assert len(rows) == len(st["steps"]) == len({s["uid"] for s in st["steps"]})
        for s in st["steps"]:
            assert s["lr"] == 3e-5 and math.isfinite(s["grad"]) and s["grad"] > 0
            ts = rows[s["uid"]]
            x = np.array(s["student"])
            y = np.array([u["target"] for u in ts])
            if tag.startswith("sft"):
                assert np.allclose(y, np.eye(3)[[u["g"] for u in ts]])
            elif tag.startswith("repair"):
                teacher = soft(np.array([u["teacher"] for u in ts]))
                gold = np.array([u["g"] for u in ts])
                miss = teacher.argmax(1) != gold
                teacher[miss] = np.eye(3)[gold[miss]]
                assert np.allclose(y, teacher, atol=1e-6)
            else:
                assert np.allclose(
                    y, soft(np.array([u["teacher"] for u in ts])), atol=1e-6
                )
            p = soft(x)
            kl = (y * (np.log(np.maximum(y, 1e-80)) - np.log(p))).sum(axis=1)
            w = (
                soft(0.65 * np.minimum(kl, 4))
                if tag.startswith(("evolve", "frozen"))
                else np.ones(6) / 6
            )
            if "Balanced" in tag:
                assert [u["g"] for u in ts].count(2) == 1
                w = np.array([1 / 3 if u["g"] == 2 else 2 / 15 for u in ts])
            grad = (p - y) * w[:, None]
            maxerr = max(maxerr, float(np.abs(grad - np.array(s["direct"])).max()))
            assert (
                maxerr < 1e-5
                and abs(w @ kl - s["loss"]) < 1e-5
                and np.allclose(s["weights"], w, atol=1e-6)
            )
            allgrad.extend(np.linalg.norm(grad, axis=1))
            loss.append(w @ kl)
        result[tag] = {
            "steps": len(loss),
            "raw_teacher_top1": sum(
                int(np.argmax(t["teacher"]) == t["g"]) for t in targets
            ),
            "replaced": sum(int(np.argmax(t["teacher"]) != t["g"]) for t in targets)
            if tag.startswith("repair")
            else 0,
            "teacher_correct": sum(
                np.argmax(t["target"]).item() == t["g"] for t in targets
            ),
            "max_gradient_error": maxerr,
            "zero_direct": int(sum(g == 0 for g in allgrad)),
            "min_grad": min(s["grad"] for s in st["steps"]),
            "effective": st["effective"],
            "parent": st["parent"],
            "child": st["child"],
        }
    for f in sorted(here.glob("*.json")):
        obj = read(f)
        if not isinstance(obj, list) or not obj or "mass" not in obj[0]:
            continue
        ids = [v["id"] for v in obj]
        assert len(ids) == len(set(ids))
        for t in obj:
            assert t["a"] == int(np.argmax(t["p"])) and t["g"] == expected[t["id"]]["g"]
            if f.stem == "before" or f.stem.endswith("_after"):
                assert pub.setdefault(t["id"], t["tokens"]) == t["tokens"]
        a = np.array([v["a"] == v["g"] for v in obj]).reshape(-1, 6)
        raw = np.array([v["raw"] == 32 + v["g"] for v in obj]).reshape(-1, 6)
        result[f.stem] = {
            "n": len(a),
            "all": int(a.all(1).sum()),
            "columns": a.sum(0).tolist(),
            "free": int(raw.all(1).sum()),
            "exact_first": int(sum(v["raw"] == v["a"] + 32 for v in obj)),
        }
    (root / (name + ".review.json")).write_text(json.dumps(result, indent=1))
    print(name, {k: v.get("all", v.get("steps")) for k, v in result.items()})


if __name__ == "__main__":
    for name in sys.argv[1:]:
        check(name, 1)
