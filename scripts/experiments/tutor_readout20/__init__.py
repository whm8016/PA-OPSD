"""Offline student-level evidence audit. This module never opens a model or an API."""

from pathlib import Path

from ..dk_teacher128 import O, card, dump, header, lines, qid, read, rows, sha
from ..dk_teacher128 import R as DK
from ..opd_evolution_research import TOK, witness
from ..opd_evolution_research.content_deck import ARCH, REFERENCE
from ..opd_evolution_research.endpoint import OFF, UPSTREAM, measure

__all__ = [
    "UPSTREAM",
    "card",
    "dump",
    "header",
    "lines",
    "measure",
    "qid",
    "read",
    "rows",
    "sha",
]

OUT = O / "tutor_readout20_20261220_r1"
PLAN = OUT / "复核约定.md"
SRC = Path(__file__).parent
B0 = DK / "joint01"
BASE = B0 / "result/responses.jsonl"
DEV = B0 / "payload/dev.jsonl"
TOUR = O / "tutor_loss20_20261220_r1"
GOLD = ARCH / "gold.jsonl"
OFFICIAL = OFF / "official/inputs.jsonl"
GEN = TOK.parent / "generation_config.json"
EOS = {151645, 151643}
PINS = {
    DEV: "5ac382f5906b83d551c0e038fd10d2f3d3c80b30788237a106696a24546c449d",
    BASE: "a0f0b96d4696870f8ab69b4932c862f8b98f3124122a7d17787e146fe7d06931",
    TOK: "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    GEN: "3a8f9087e486054c8a4a08dae2e5a3ba62e23da212b5b8c08bc42cb983c3459f",
    OFFICIAL: "fc5fcec34c52d932be0d2c96d0d473c9e6547004fae2e27a700fca914fb9a287",
    GOLD: REFERENCE,
    Path(
        witness.__file__
    ): "b2bccb869648f4d2b64cdc5f8d6d53270364b30829c55bca7ab9c715b00ae598",
}
