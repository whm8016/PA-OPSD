"""Independent second reading. No training, generation or remote calls."""

import json
import re
from datetime import datetime
from pathlib import Path

from ..dk_teacher128 import O, dump, lines, read, rows, sha
from ..tutor_readout20 import DEV, PINS, TOK, header, qid, witness
from ..tutor_readout20 import PLAN as RULES

ROOT = O / "tutor_agree20_20261220_r1"
SRC = Path(__file__).parent
PLAN = ROOT / "抽样计划.md"
SAMPLE = ROOT / "sample01"
SEED = 20261220
TOTAL = 18
N = 24
BINDINGS = {
    RULES: "7e9b0cf372dcb607a079a75ecd0cf47b52c6d6e8d81caf5fcd56904eecc16304",
    PLAN: "67fb8a9e5c67e94d06ece45e4b9d4004756566b68a6680db52bd0e878d2db97d",
    DEV: PINS[DEV],
    TOK: PINS[TOK],
    Path(witness.__file__): PINS[Path(witness.__file__)],
    Path(
        "scripts/experiments/tutor_readout20/audit.py"
    ): "95792c87ee87de3ccfc93f4b353f2cb614a0a2008da6fe587981b4a48c305ea7",
}
__all__ = [
    "DEV",
    "TOK",
    "O",
    "dump",
    "header",
    "lines",
    "qid",
    "read",
    "rows",
    "sha",
    "witness",
]


def stage(tag):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_]{0,54}", tag):
        raise ValueError("Invalid stage")
    return ROOT / tag


def stamp():
    return datetime.now().astimezone().isoformat()


def log(dest, event, **attrs):
    with (dest / "status.jsonl").open("a", encoding="utf8") as stream:
        print(
            json.dumps({"at": stamp(), "event": event, **attrs}, ensure_ascii=False),
            file=stream,
        )


def freeze(dest, name, paths, **fields):
    file = dest / name
    out = {"time": stamp(), "files": {f: sha(dest / f) for f in paths}, **fields}
    dump(file, out)
    return sha(file)


def signed(dest, name):
    info = read(dest / name)
    assert all(sha(dest / f) == h for f, h in info["files"].items())
    return info
