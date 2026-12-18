"""Verify every public prompt, all returned tokens and the exact first bracket boundary."""

import json
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

from .prepare import BATCH, LIMIT, OLD, TOK, build, load, read, sha


def verify(root, mode):
    assert __debug__ and mode in ("probe", "full")
    d = root / mode
    src = root / "packet"
    assert (root / (mode + ".exit")).read_text().strip() == "0"
    meta = load(root / "packet.json")
    assert meta["prepare"] == sha(Path(__file__).with_name("prepare.py")) and meta[
        "tokenizer"
    ] == sha(TOK)
    assert all(sha(src / k) == v for k, v in meta["files"].items())
    assert all(sha(root / k) == v for k, v in meta["local"].items())
    key, txt, cases = map(list, build())
    assert (
        key == read(root / "key.jsonl")
        and txt == read(root / "messages.jsonl")
        and cases == read(src / "inputs.jsonl")
    )
    cfg = load(d / "config.json")
    assert cfg["base"] == "a09a35458c702b33eeacc393d103063234e8bc28" and cfg[
        "code"
    ] == sha(src / "forward.py")
    assert (
        cfg["config"] == load(src / "config.json")
        and cfg["greedy"]
        and not cfg["cuda"]
        and cfg["updates"] == 0
        and cfg["dtype"] == "bf16"
    )
    assert (
        sha(OLD / "uniform/adapter/adapter_model.safetensors")
        == cfg["config"]["arm"]["adapter"]
    )
    tok = Tokenizer.from_file(str(TOK))
    report = load(d / "ok.json")
    f = d / "responses.jsonl"
    assert (
        report["binding"] == cfg
        and report["output"] == sha(f)
        and report["verified"] == 392
    )
    rows = read(f)
    assert len(rows) == report["rows"] == (BATCH if mode == "probe" else 110)
    if mode == "full":
        assert cfg == load(root / "probe/verified.json")["binding"]
        assert rows[:BATCH] == read(root / "probe/responses.jsonl")
    counts = {"bracket": 0, "limit": 0, "eos": 0}
    for i, r in enumerate(rows):
        assert r["index"] == i and len(r["answers"]) == 4
        b = i - i % BATCH
        width = max(len(x) for v in cases[b : b + BATCH] for x in v["ids"])
        for a, vec in zip(r["answers"], cases[i]["ids"], strict=True):
            assert a["prompt_tokens"] == len(vec) and a["width"] == width
            ids = a["tokens"]
            assert (
                1 <= len(ids) <= LIMIT
                and tok.decode(ids, skip_special_tokens=True) == a["text"]
            )
            assert not any(v in cfg["eos"] for v in ids[:-1])
            assert not re.search(
                r"\[\d+\]", tok.decode(ids[:-1], skip_special_tokens=True)
            )
            flag = (
                "bracket"
                if re.search(r"\[\d+\]", a["text"])
                else "eos"
                if ids[-1] in cfg["eos"]
                else "limit"
            )
            assert flag == a["reason"] and (flag != "limit" or len(ids) == LIMIT)
            counts[flag] += 1
    out = {
        "rows": len(rows),
        "binding": cfg,
        "hash": sha(f),
        "reasons": counts,
        "check": sha(Path(__file__)),
        "elapsed": report["time"],
    }
    with (d / "verified.json").open("x") as handle:
        json.dump(out, handle, indent=2)
    print(mode, len(rows), counts, report["time"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]), sys.argv[2])
