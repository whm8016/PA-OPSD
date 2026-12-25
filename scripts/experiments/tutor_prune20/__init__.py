"""Ablate the stems of equal numbers of displayed successes versus errors."""

from pathlib import Path

from .. import tutor_harness20 as d

ROOT = d.O / "tutor_prune20_20261220_r1"
SRC = Path(__file__).parent
PROBE = d.ROOT / "probe01"
LABELS = d.ROOT / "observed02"
ARMS = ("public", "joint", "select", "W", "Wm", "Rm")
PRIMARY = ("Wm", "Rm")
CONTRASTS = (
    PRIMARY,
    ("W", "joint"),
    ("select", "W"),
    ("select", "joint"),
    ("Wm", "joint"),
    ("Rm", "joint"),
    ("W", "Wm"),
)
REVIEWED = ("同构", "变式", "步骤")
PINS = {
    **d.PINS,
    PROBE
    / "payload/gpu.py": "d412528e963ba90295da975780ca1ac8867d05faeafb7cb6ceb00f86f419c52d",
    PROBE
    / "panel.jsonl": "237dbe74702770612981ff414ea740a758d8b6670ec8bd89c53a6f0fd4fd0cd9",
    PROBE
    / "result/scores.jsonl": "40ecc131aea108cfa512ab896a2bcd32263da05d1bea4819c2c9545518199f44",
    LABELS
    / "labels.jsonl": "3ef71fa158dd67a0112ec903a1cba30db77206e893232a05f40354d8109532f0",
    LABELS
    / "frozen.json": "83d0fcb615ee0243b6a2188094935d9503d5f19155f04d97e6c5d0189b416f43",
    d.ROOT
    / "check01/recheck.jsonl": "20caad5830b3b9373a9a212509d824ff3407b8b9e06057c5b21a474a17e38838",
}
