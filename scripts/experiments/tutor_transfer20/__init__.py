"""Controlled checks of public-card use by saved LongTutor student adapters."""
from pathlib import Path
from ..tutor_loss20 import (O,DK,R as LOSS,P,BASE,DEV,read,dump,rows,lines,sha)
ROOT = O / "tutor_transfer20_20261220_r1"
SRC = Path(__file__).parent
PLAN = ROOT / "方案.md"
FB = O / "tutor_feedback20_20261220_r1"
D = O / "tutor_harness20_20261220_r1"
M = O / "tutor_cemask20_20261220_r1"
ARM = {**{f"b{i}": LOSS/f"b{i}_fit01" for i in range(9)},
       "select":D/"select_fit01","brief":D/"brief_fit01","live":FB/"live01","always":FB/"always01",
       "mask":M/"mask_fit01","placebo":M/"placebo_fit01"}
DEV_SHA="5ac382f5906b83d551c0e038fd10d2f3d3c80b30788237a106696a24546c449d"
RAW=DK/"joint01/result/responses.jsonl"
RAW_SHA="a0f0b96d4696870f8ab69b4932c862f8b98f3124122a7d17787e146fe7d06931"
