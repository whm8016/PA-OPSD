"""Reconstruct all input pairs and independently check the files returned by the probe."""

import json
import sys
from pathlib import Path

import numpy as np

from .prepare import ARMS, build, load, read, sha


def check(root, mode):
    assert __debug__ and mode in ("probe", "full")
    part = root / mode
    src = root / "packet"
    assert (root / (mode + ".exit")).read_text().strip() == "0"
    assert sha(src / "forward.py") == sha(Path(__file__).with_name("forward.py"))
    manifest = load(root / "packet.json")
    assert all(sha(src / k) == v for k, v in manifest["files"].items())
    rows, digits = build()
    cfg = load(src / "config.json")
    assert rows == read(src / "inputs.jsonl") and digits == cfg["digits"]
    assert len(rows) == cfg["n"] == 140
    ok = load(part / "ok.json")
    b = ok["binding"]
    assert b == load(part / "config.json") and b["config"] == cfg
    assert (
        b["updates"] == 0
        and not b["cuda"]
        and b["dtype"] == "bf16"
        and b["threads"] == 6
    )
    assert b["base"] == "a09a35458c702b33eeacc393d103063234e8bc28" and b["code"] == sha(
        src / "forward.py"
    )
    assert ok["mode"] == mode and ok["n"] == (12 if mode == "probe" else 420)
    if mode == "full":
        assert load(root / "probe/verified.json")["binding"] == b
    else:
        rows = rows[:4]
    files = {}
    for d in ARMS:
        arm = d.name
        obj = load(part / (arm + ".json"))
        path = part / (arm + ".jsonl")
        digest = sha(path)
        assert (
            obj["binding"] == b
            and obj["arm"] == arm
            and obj["n"] == len(rows)
            and obj["verified"] == 392
            and obj["output"] == digest
        )
        assert (
            sha(d / "adapter/adapter_model.safetensors") == cfg["arms"][arm]["adapter"]
        )
        assert sha(d / "adapter/adapter_config.json") == cfg["arms"][arm]["config"]
        out = read(path)
        if mode == "full":
            assert out[:4] == read(root / "probe" / path.name)
        for r, x in zip(rows, out, strict=True):
            assert all(r[k] == x[k] for k in ["id", "qid", "a", "b", "high", "diff"])
            assert x["tokens"] == len(r["ids"][0]) == len(r["ids"][1])
            vals = np.array(x["digit_logp"])
            assert vals.shape == (2, len(x["high"]) + 1, 10) and np.isfinite(vals).all()
            assert (vals <= 0).all() and (np.exp(vals).sum(-1) <= 1.00001).all()
            assert np.shape(x["greedy"]) == vals.shape[:2]
            for z, vec in zip(np.ravel(x["greedy"]), vals.reshape(-1, 10), strict=True):
                if z in digits:
                    assert vec[digits.index(z)] == vec.max()
        files[arm] = {"hash": digest, "elapsed": obj["elapsed"]}
    with (part / "verified.json").open("x") as f:
        json.dump(
            {"binding": b, "files": files, "rows": len(rows), "rss": ok["rss"]},
            f,
            indent=2,
        )
    print(mode, len(rows), ok["rss"], files)


if __name__ == "__main__":
    check(Path(sys.argv[1]), sys.argv[2])
