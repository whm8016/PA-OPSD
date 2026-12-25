"""Fixed-panel CE ablation. Local preparation and verification only."""

from pathlib import Path

from ..dk_teacher128 import O
from ..tutor_readout20 import B0, TOUR

ROOT = O / "tutor_cemask20_20261220_r1"
SRC = Path(__file__).parent
ANCHOR = TOUR / "b0_smoke03"
REFS = O / "tutor_harness20_20261220_r1/refs01"
ROLL = B0 / "result/rollouts.jsonl"
PINS = {
    REFS
    / "verified.json": "6323c2b769e0df9596b75cadb55d5d80287f794cbd4f172955ba83cd01118b92",
    REFS
    / "references.jsonl": "c9eca56419e07a6e72d1d892074180abe513fda1db0c7460e0e72a2d1b28926d",
    ROLL: "cd5355b1e099cdaadc85a5ae91f52921307c1fba56836a1433a19bcb88bee193",
    ANCHOR
    / "payload/bind.json": "17ebf58aa61139eeae9f9f0b072c41e93c16e9d4811aec36254c87c97d7b8058",
    ANCHOR
    / "verified.json": "d704c9d690212221e98db3eff4d32ea082ae9b6c1b6e01298f816b0d3ea5fb86",
    ANCHOR
    / "returned.json": "7cf860bc95be662a96912d76de9a800e35d56242eaacb34a854b22a810c53e56",
}
