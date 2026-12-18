"""Replay existing receipts only after choices are frozen."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ..harness.cross_scores import KEYS, stat, vector
from .pack import ALIGN, FOLDERS, NAMES, REP, extract, load, read, sha, write


def bind(pub, meta):
    q = ALIGN / "model_queue01"
    e = ALIGN / "model_evaluation"
    config = load(e / "config.json")
    queue = load(q / "manifest.json")
    protocol = config["protocol"]
    bundle = (
        ALIGN.parent
        / "longtutor_reeval_gold140/official_base_vs_memory_first_20261123/bundle"
    )
    assert protocol["scorer"] == sha(
        bundle / "upstream/compute_ai_tutor_eval_metrics.py"
    )
    assert protocol["gold"] == sha(bundle / "gold.jsonl")
    assert protocol["endpoint"] == "https://myai.bupt.edu.cn/llm-gw/v1"
    assert protocol == queue["protocol"] and protocol["ids"] == [v["id"] for v in pub]
    assert config["queue"] == sha(q / "manifest.json") and queue["jobs_hash"] == sha(
        q / "jobs.jsonl"
    )
    assert (
        protocol["judge"] == "deepseek-v4-flash"
        and protocol["upstream"] == "ba40af3b9e976f5960c42a15a645c0e9c3a7d718"
    )
    jobs = read(q / "jobs.jsonl")
    assert len(jobs) == 280
    cache = {}
    hashes = {}
    for i, d in enumerate(FOLDERS):
        arm = d.name
        folder = e if i >= 4 else d / "evaluation"
        cfg = load(folder / "config.json")
        assert all(cfg[k] == v for k, v in protocol.items()) if i < 4 else cfg == config
        digest = queue["binding"][arm] if i >= 4 else cfg["sha256"][arm]
        assert (
            sha(d / "generate/responses.jsonl") == digest == meta["sources"][arm]["dev"]
        )
        orig = {r["id"]: r["content"] for r in read(d / "generate/responses.jsonl")}
        assert all(v["texts"][i] == orig[v["id"]] for v in pub)

        def get(file, folder=folder, arm=arm, orig=orig):
            f = folder / (file + ".jsonl")
            hashes[str(f)] = sha(f)
            rows = [x for x in read(f) if x["arm"] == arm]
            if folder == e:
                for x in rows:
                    job = jobs[x["slot"] - 1]
                    assert (
                        job["arm"] == arm
                        and job["id"] == x["id"]
                        and orig[x["id"]] == job["content"]
                    )
            return rows

        scores = get("scores")
        failures = get("failures")
        calls = get("calls")
        assert all(
            sorted(x["id"] for x in series) == sorted(orig)
            for series in (scores + failures, calls)
        )
        assert all(
            x.get("model", protocol["judge"]) == protocol["judge"] for x in calls
        )
        assert {x["id"] for x in scores} <= {
            x["id"]
            for x in calls
            if x.get("model") == protocol["judge"] and x.get("status", 200) == 200
        }
        cache[arm] = {r["id"]: r["content_scores"] for r in scores}
    return cache, {"protocol": protocol, "files": hashes, "new_calls": 0}


def run(root, frozen, out):
    assert __debug__
    out.mkdir()
    lock = load(frozen / "lock.json")
    p = root / "pack01"
    assert lock["study"] and sha(frozen / "choices.jsonl") == lock["choices"]
    assert (
        sha(p / "public.jsonl") == lock["input"]
        and sha(root / "fit01/model.json") == lock["model"]
    )
    for file, digest in lock["code"].items():
        assert sha(Path(__file__).with_name(file)) == digest
    pub = read(p / "public.jsonl")
    meta = load(p / "manifest.json")
    assert meta["names"] == NAMES
    cache, info = bind(pub, meta)
    choices = read(frozen / "choices.jsonl")
    rows = []
    for r, v in zip(pub, choices, strict=True):
        assert r["id"] == v["id"] and v["content"] == r["texts"][v["selection"]["main"]]
        mapping = {
            **{k: k for k in NAMES},
            **{k: NAMES[i] for k, i in v["selection"].items()},
        }
        rows.append(
            {
                "id": r["id"],
                "qid": extract(r["public"])[0],
                "source": mapping,
                "scores": {k: c.get(r["id"]) for k, c in cache.items()},
            }
        )
    write(out / "paired.jsonl", rows)
    result = {
        "lock": lock,
        "receipts": info,
        "keys": KEYS,
        "arms": {},
        "pairs": {},
        "math": {},
    }
    for k in rows[0]["source"]:
        selected = [
            v["items"][NAMES.index(x["source"][k])]
            for v, x in zip(choices, rows, strict=True)
        ]
        ok = [x for x in rows if x["scores"][x["source"][k]] is not None]
        result["arms"][k] = dict(
            **stat(rows, {k: 1}),
            valid=len(ok),
            observed=stat(ok, {k: 1})["bounds"][0],
            sources=Counter(x["source"][k] for x in rows),
            backed=sum(v["x"]["hist_only"] for v in selected),
            off=sum(v["x"]["hist_off"] for v in selected),
            wrong=sum(v["x"]["hist_wrong"] for v in selected),
            arithmetic=sum(v["x"]["false_eq"] for v in selected),
            length=float(np.mean([v["x"]["size"] for v in selected])),
        )

    def compare(a, b):
        c = {a: 1, b: -1}
        ok = [
            x for x in rows if all(x["scores"][x["source"][k]] is not None for k in c)
        ]
        result["pairs"][a + "-" + b] = {
            "full": stat(rows, c),
            "complete": stat(ok, c),
            "switch": sum(x["source"][a] != x["source"][b] for x in rows),
        }

    for k in rows[0]["source"]:
        if k != "main" and not k.startswith("two_"):
            compare("main", k)
        if k != "uniform":
            compare(k, "uniform")
        if k.startswith("two_"):
            for b in ("joint314", "sft314"):
                compare(k, b)
    mean = {k: 1 / 6 for k in NAMES}
    result["average"] = stat(rows, mean)
    result["main_average"] = stat(rows, {"main": 1, **{k: -v for k, v in mean.items()}})
    complete = [x for x in rows if all(x["scores"].values())]
    result["pool_diagnostic"] = {
        "n": len(complete),
        "oracle": float(
            np.mean([max(vector(v)[4] for v in x["scores"].values()) for x in complete])
        ),
    }
    book = {x["code"]: x for x in read(REP / "math_read.jsonl")}
    flags = {}
    for v in read(REP / "math_audit.jsonl"):
        i = int(v["index"])
        arm = v["arm"]
        assert (
            pub[i]["texts"][NAMES.index(arm)] == book[v["code"]]["text"]
            and str(v["qid"]) == rows[i]["qid"]
        )
        flags[i, arm] = v["flag"]
    indices = sorted({i for i, _ in flags})
    assert len(indices) == 36 and len(flags) == 72
    for k in rows[0]["source"]:
        if k.startswith("two_") or k in ["joint314", "sft314"]:
            result["math"][k] = Counter(flags[i, rows[i]["source"][k]] for i in indices)
    (out / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), "utf8"
    )
    for k, v in result["arms"].items():
        print(
            k,
            v["valid"],
            [round(a[4], 4) for a in v["bounds"]],
            v["backed"],
            v["arithmetic"],
            round(v["length"], 1),
        )
    for k in [
        "main-uniform",
        "main-consensus",
        "main-rule",
        "main-rank",
        "main-shuffle_guard",
        "two_main-sft314",
    ]:
        v = result["pairs"][k]
        print(
            k,
            [[round(a[4], 4) for a in v["full"][f]] for f in ("bounds", "ci")],
            v["complete"]["wtl"],
            v["complete"]["flip_p"],
        )
    print(result["math"]["two_main"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
