"""Retrospective next-token supervision on identical 420 SFT drafts."""
from pathlib import Path
from ..tutor_loss20 import O, BASE, DK, FIT, P, dump, lines, rows, sha, read

R=O/"tutor_critic20_20261220_r1"
SRC=Path(__file__).parent
C=O/"tutor_feedback20_20261220_r1"/"matched01"
D=O/"tutor_harness20_20261220_r1"
D0=D/"probe01"
PRE=D/"observed02"
NOTES=PRE/"labels.jsonl"
DRAFT=DK/"draft01/result/draft.jsonl"
ARCHIVE=D0/"result/scores.jsonl"
PLAN=R/"方案.md"
PINS={PRE/"frozen.json":"83d0fcb615ee0243b6a2188094935d9503d5f19155f04d97e6c5d0189b416f43",
      D0/"verified.json":"5d5bcd3970ad14786d1969c0cabe14490d4b4103cc88ca0352edcd64adea0388",
      ARCHIVE:"40ecc131aea108cfa512ab896a2bcd32263da05d1bea4819c2c9545518199f44",
      FIT:"ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
      P/"code.zip":"96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
      DK/"feedback_source.jsonl":"cdbaa0cc183b5163fe332faa1f0f8e875fa6f5a628585d7bf4dc6d29b22b39eb"}
BASES=("public","joint","math","neutral")
ARMS=BASES+("dk","own","dk_hide","own_hide","clue","generic")
LOSSES=("forward","reverse","js","entropy")
