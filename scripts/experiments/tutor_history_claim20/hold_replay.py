"""Independent replay of the alternate-review subset and its archived SFT inputs."""

import ast
import math
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from ..tutor_readout20.audit import prompt
from .hold_deal import ARMS, DEV, OLD, ROOT, TOK, Tokenizer, dump, read, rows, sha


def check_stage():
    plan = read(OLD / "plan.json")
    panel = Path(plan["manifest"])
    assert sha(panel) == plan["panel"]
    fit = read(panel)["fit"]
    assert len(set(fit)) == len(fit) == 128
    assert not {i.split("||")[0] for i in fit} & {
        v["id"].split("||")[0] for v in rows(DEV)
    }
    assert (
        sha(TOK) == "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    )
    tok = Tokenizer.from_file(str(TOK))
    inputs = {}
    proof = {"fit": len(fit), "parent": plan["parent"], "panel": plan["panel"]}
    for arm, tag in ARMS.items():
        raw = OLD / tag
        payload, result = raw / "payload", raw / "result"
        bind, done = read(payload / "bind.json"), read(result / "done.json")
        log = read(raw / "returned.json")
        assert log["exit"] == 0
        assert bind["parent"] == plan["parent"] == done["teacher"]
        assert bind["plan"] == sha(OLD / "plan.json")
        assert all(sha(payload / k) == h for k, h in bind["sha"].items())
        assert all(
            sha(result / k) == log["files"][f"result/{k}"]
            for k in (
                "steps.jsonl",
                "rollouts.jsonl",
                "done.json",
                "adapter/adapter_model.safetensors",
            )
        )
        assert not bind["smoke"] and not done["smoke"]
        assert bind["arm"] == done["arm"] == tag[:-2]
        assert done["seed"] == 42 and done["steps"] == 32
        learner = ast.parse((payload / "learn.py").read_text("utf8"))
        stage = ast.unparse(
            next(
                f
                for f in learner.body
                if isinstance(f, ast.FunctionDef) and f.name == "train"
            )
        )
        assert "if arm in ('continue', 'demo'):" in stage
        assert "batch, 'sft420', opt, params" in stage and "lr=5e-05" in stage
        if arm == "hc":
            base_stage = stage
        else:
            assert stage == base_stage
        with zipfile.ZipFile(payload / "code.zip") as archive:
            code = archive.read(
                "scripts/experiments/study_cards/plan_a/train.py"
            ).decode()
            loss = code.split("def loss_for(", 1)[1].split('if arm == "grpo":', 1)[0]
            assert (
                'if arm in ("sft", "sft420"):' in loss
                and "cross_entropy(x.float(), y)" in loss
            )
        ins = rows(payload / "fit.jsonl")
        inputs[arm] = ins
        targets = rows(result / "rollouts.jsonl")
        updates = rows(result / "steps.jsonl")
        assert fit == [x["id"] for x in ins] == [x["id"] for x in targets]
        assert [z["batch"] for z in updates] == list(range(1, 33))
        for row, rollout in zip(ins, targets, strict=True):
            assert "teacher" not in row and "teacher" not in rollout
            assert prompt(tok, row["public"]) == rollout["prompt"]
            assert (
                tok.encode(row["content"], add_special_tokens=False).ids + [151645]
                == rollout["tokens"]
            )
        for i, state in enumerate(updates):
            assert (
                state["updated"] and state["base_equal"] and state["active_groups"] == 4
            )
            assert all(0 < state[k] < math.inf for k in ("grad", "logit_delta"))
            assert len(state["direct_grad"]) == len(targets[4 * i]["tokens"])
            assert (
                all(math.isfinite(v) for v in state["direct_grad"])
                and max(state["direct_grad"]) > 0
            )
            assert (
                sum(len(x["tokens"]) for x in targets[4 * i : 4 * i + 4])
                == state["tokens"]
            )
        proof[arm] = {
            "dev": bind["sha"]["dev.jsonl"],
            "bind": sha(payload / "bind.json"),
            "targets": sha(result / "rollouts.jsonl"),
            "steps": sha(result / "steps.jsonl"),
            "updated": len(updates),
            "tokens": sum(z["tokens"] for z in updates),
            "direct_grad_positions": sum(len(z["direct_grad"]) for z in updates),
            "direct_nonzero": sum(v > 0 for z in updates for v in z["direct_grad"]),
            "grad_min": min(z["grad"] for z in updates),
            "delta_min": min(z["logit_delta"] for z in updates),
            "adapter": sha(result / "adapter/adapter_model.safetensors"),
        }
    assert proof["hc"]["dev"] == proof["hd"]["dev"]
    assert proof["hc"]["adapter"] != proof["hd"]["adapter"]
    source = rows(OLD / "demo_source.jsonl")
    for hc, hd, s in zip(inputs["hc"], inputs["hd"], source, strict=True):
        assert hc["id"] == hd["id"] == s["id"]
        assert hc["public"] == hd["public"] and hc["prediction"] == hd["prediction"]
        assert hd["content"] == (s["text"] if s["used"] else hc["content"])
        assert bool(s["used"]) == (hd["content"] != hc["content"])
    proof["changed"] = sum(bool(v["used"]) for v in source)
    proof["demo_source"] = sha(OLD / "demo_source.jsonl")
    return proof


def independent(score):
    assert (
        sha(score / "verified.json")
        == "8acb24c16cf2d70b6e220deb11bbe4f835fd3ef8b9d7596b48b10bb2bdaba9ef"
    )
    receipt = read(score / "verified.json")
    assert all(sha(score / k) == v for k, v in receipt["files"].items())
    assert sha(ROOT / "holdmarks01/lock.json") == receipt["lock"]
    assert sha(ROOT / "holddeck01/frozen.json") == receipt["source"]
    lock = read(ROOT / "holdmarks01/lock.json")
    assert sha(ROOT / "holdmarks01/labels.jsonl") == lock["labels"]
    labels = {m["key"]: m for m in rows(ROOT / "holdmarks01/labels.jsonl")}
    people = {q["pid"]: q["qid"] for q in rows(ROOT / "holddeck01/people.jsonl")}
    links = rows(ROOT / "holddeck01/private/links.jsonl")
    blinded = {v["key"]: v for v in rows(ROOT / "holddeck01/blind.jsonl")}
    assert len(people) == 116 and len(labels) == len(links) == len(blinded) == 232
    arm_rows = {}
    for link in links:
        x = labels[link["key"]]
        note = blinded[x["key"]]
        assert x["pid"] == link["pid"] == note["pid"] and x["qid"] == people[x["pid"]]
        assert x["quote"] in note["text"]
        f = x["flags"]
        assert x["D"] == bool(set(f) & {"Q", "R", "W"})
        assert x["category"] == f[0]
        e = {k: k in f for k in "DQRWVUHNPSBAGOXCYLITZK"}
        e.update(
            {
                "D_no_id": e["D"] and not x["numbers"],
                "D_no_square": e["D"]
                and not re.search(r"[\[【]\s*\d+\s*[\]】]", note["text"]),
                "conservative": x["conservative"],
                "expanded": x["expanded"],
                "any_personal": bool(set(f) & {"A", "G"}),
                "U_partial": e["S"] and e["U"],
                "matched_or_conflict": e["D"] or e["V"],
                "cited_without_id": e["K"] and e["S"],
                "cause_or_guess": e["C"] or e["Y"],
            }
        )
        arm_rows[x["pid"], link["arm"]] = e
    qids = sorted(set(people.values()))
    assert len(qids) == 76 and len(arm_rows) == 232
    draws = np.random.default_rng(42).choice(76, size=(20000, 76), replace=True)
    freq = np.zeros((20000, 76), dtype=np.int32)
    np.add.at(freq, (np.arange(20000)[:, None], draws), 1)
    number = Counter(people.values())
    denominator = freq @ np.array([number[k] for k in qids])
    verified = {}
    old = read(score / "summary.json")["metrics"]
    for key in arm_rows[1, "hc"]:
        group = np.zeros(76, dtype=int)
        counts = Counter()
        for i, q in people.items():
            a, b = [int(arm_rows[i, t][key]) for t in ("hc", "hd")]
            group[qids.index(q)] += b - a
            counts[a, b] += 1
        left, right = counts[1, 0] + counts[1, 1], counts[0, 1] + counts[1, 1]
        low, high = np.percentile((freq @ group) / denominator * 100, [2.5, 97.5])
        t = {
            "hc": left,
            "hd": right,
            "new": counts[0, 1],
            "gone": counts[1, 0],
            "both": counts[1, 1],
            "neither": counts[0, 0],
            "hd_minus_hc_pp": round((right - left) * 100 / 116, 5),
            "low_pp": round(float(low), 5),
            "high_pp": round(float(high), 5),
        }
        assert key not in old or old[key] == t, key
        verified[key] = t
    return verified


if __name__ == "__main__":
    assert (
        __debug__ and len(sys.argv) == 2 and re.fullmatch(r"holdreplay\w+", sys.argv[1])
    )
    score = ROOT / "holdscore01"
    out = ROOT / sys.argv[1]
    stats, stage = independent(score), check_stage()
    out.mkdir(exist_ok=False)
    dump(out / "training.json", stage)
    dump(out / "paired.json", stats)
    shutil.copy(__file__, out)
    dump(
        out / "verified.json",
        {
            "from": sha(score / "verified.json"),
            "people": 116,
            "draws": 20000,
            "seed": 42,
            "api": 0,
            "steps": 0,
            "files": {p.name: sha(p) for p in out.iterdir()},
        },
    )
    print(stats["D"], stage["changed"])
