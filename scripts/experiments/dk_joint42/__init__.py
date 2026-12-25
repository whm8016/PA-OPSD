"""Restart a student at joint-42, keeping the historical SFT420 self-teacher."""

import datetime
import os
import subprocess
import sys
from pathlib import Path

__all__ = [
    "OLD",
    "PANEL",
    "PRE",
    "PRIOR",
    "TEACHER",
    "card",
    "header",
    "hidden",
    "lines",
    "prior_rows",
    "qid",
]

from ..dk_teacher128 import (
    BASE as TEACHER,
)
from ..dk_teacher128 import (
    PANEL,
    PRE,
    O,
    card,
    dump,
    header,
    hidden,
    lines,
    qid,
    read,
    rows,
    sha,
)
from ..dk_teacher128 import (
    SRC as PRIOR,
)
from ..dk_teacher128 import (
    R as OLD,
)
from ..dk_teacher128 import (
    load as prior_rows,
)

R = O / "dk_joint42_128_20261220_r1"
SRC = Path(__file__).parent
G = O / "grounded_opd_bupt_20261215_r1"
H = O / "tutor_handoff_20261216_r1/grade01"
START = "d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0"
CFG = "16bbc533a256daa7ad47adf1afbb47a448d98f6ad16521edfb9a9a546d1fdb28"
FROZEN = G / "uniform/generate/responses.jsonl"
DEV = G / "panel01/inputs/dev.jsonl"
DEVICES = {
    21592: "GPU-8c0948a6-c2e0-57ec-9b05-beabc254d42b",
    21647: "GPU-7d80f4ff-28eb-54ee-af65-995134cc03ba",
}
ARMS = ("a", "b")
PIN = {
    FROZEN: "6f7795fbe33da2164cff3691dc3f8f7199da0bed238d4fc59e1ec546ab6b44fd",
    DEV: "49f71a9be049c7c2ca789c0c3ddc17c47199ab50cdf0a9bcfebd760c7c42b76d",
    G / "uniform/adapter/adapter_model.safetensors": START,
    G / "uniform/adapter/adapter_config.json": CFG,
    OLD
    / "joint.jsonl": "ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
    OLD
    / "demo.jsonl": "9af3ae27b9ea567fb320ad647dc9c1925cdcb4e696e617a51ae2f15cb4283d1a",
    OLD
    / "demo_source.jsonl": "0c3538b0e5a56172e0e5d2038dbe939458c08f64b8e8f699b0233a22a038bc1e",
    OLD
    / "joint01/result/rollouts.jsonl": "cd5355b1e099cdaadc85a5ae91f52921307c1fba56836a1433a19bcb88bee193",
    OLD
    / "demo01/result/rollouts.jsonl": "69ba465620dc82b699769cbf5f12609f43040c5ea0334f3a1efd77b6dfcb8cd7",
    PRIOR
    / "learn.py": "e250f417ca94c1247349292f311a8c448b5b9bbdb9ccf4b2d62f9bda90176c88",
    PRE
    / "code.zip": "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
    H
    / "paired.jsonl": "e46ca8d750cde99817a20e9438776c0ab8a6a60fc3bc3f8f2b41d50254e643f6",
    H
    / "audited.jsonl": "7d58fc8a918cd3f6073d944dc68e778372f8ed31124b0d1ab93126fd94ce33f9",
}


def launch(mod, args):
    assert mod in {"remote", "grade", "idle", "replay"}
    tag = datetime.datetime.now().astimezone().strftime("%H%M%S_%f") + "_" + mod
    log = R / (tag + ".log")
    with log.open("xb") as stream:
        p = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-u",
                "-X",
                "utf8",
                "-m",
                __package__ + "." + mod,
                *args,
            ],
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
            env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"},
        )
    dump(R / (tag + ".start.json"), dict(args=args, pid=p.pid, mod=mod, log=str(log)))
    print(p.pid, log)


def load():
    plan = read(R / "plan.json")
    assert plan["start"] == START and plan["teacher"] == TEACHER
    for f, h in plan["files"].items():
        assert sha(R / f) == h, f
    return rows(R / "a.jsonl"), rows(R / "dev.jsonl")
