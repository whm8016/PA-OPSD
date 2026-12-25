"""Paired first-turn supervision experiments for LongTutor."""
import os
from pathlib import Path
from ..dk_teacher128 import R as DK, O, BASE, rows, dump, lines, read, sha, hidden

R = O / "tutor_loss20_20261220_r1"
SRC = Path(__file__).parent
P = DK / "joint01" / "payload"
DEV = P / "dev.jsonl"
FIT = P / "fit.jsonl"
BASELINE = DK / "joint01"
PORT = int(os.environ.get("TUTOR20_PORT","21647"))
UUID = {21647:"GPU-7d80f4ff-28eb-54ee-af65-995134cc03ba",
        21592:"GPU-8c0948a6-c2e0-57ec-9b05-beabc254d42b"}[PORT]
NEXT=O/"dk_joint42_128_20261220_r1"
MODES = {"b0":"forward3", "b1":"forward", "b2":"reverse", "b3":"jsd"}
WITH_SCALE = {**MODES,"b4":"jsd4"}
