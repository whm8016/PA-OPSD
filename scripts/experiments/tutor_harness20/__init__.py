"""Paired history and mathematical-step interventions for the frozen matched SFT."""

import hashlib
from pathlib import Path

from ..dk_teacher128 import (
    BASE,
    PANEL,
    O,
    card,
    dump,
    header,
    lines,
    qid,
    read,
    rows,
    sha,
)
from ..dk_teacher128 import R as DK

__all__ = [
    "BASE",
    "DK",
    "PANEL",
    "O",
    "card",
    "dump",
    "header",
    "lines",
    "qid",
    "read",
    "rows",
    "sha",
]

ROOT = O / "tutor_harness20_20261220_r1"
SRC = Path(__file__).parent
J = DK / "joint01"
LOSS = O / "tutor_loss20_20261220_r1"
ORIG_DEV = O / "gold_evidence_first/inputs_v1/dev_prompts.jsonl"
RAW = O / "gold_evidence_first/inputs_v1/sft_memory_first.jsonl"
TOK = O / "gold_evidence_first/opd_variants/anchor/tokenizer.json"
ITEMS = O / "structure420_20261219_r1/release/teacher_only/items.jsonl"
INDEX = O / "transfer420_20261219_r1/build03/teacher_only"
ARMS = ("public", "joint", "brief", "other", "select", "neutral", "math")
PINS = {
    ORIG_DEV: "7ca529fc271f60a28202f8066f5c9640e500dade24d609f635a4e017ce3b722c",
    DK
    / "plan.json": "626058f7b73300b3c91e01652465018b5a03402db867873867cbdeeeba38d033",
    PANEL: "6b9a8ee41a4de3d38c22afc970d298b7d1864a1c2053e341bdbca14d51c4ae26",
    J
    / "payload/code.zip": "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
    J
    / "payload/gpu.py": "ff7129a96255012232203c471908ecb1569544684171661fa21df58c33737528",
    J
    / "payload/learn.py": "1d0bd6e3d1503f10642f2431e05ea87a0b1f11e40fd73b06605d39486f643377",
    J
    / "payload/fit.jsonl": "ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
    J
    / "result/rollouts.jsonl": "cd5355b1e099cdaadc85a5ae91f52921307c1fba56836a1433a19bcb88bee193",
    J
    / "result/responses.jsonl": "a0f0b96d4696870f8ab69b4932c862f8b98f3124122a7d17787e146fe7d06931",
    DK
    / "draft01/result/draft.jsonl": "e7bac47bd8b7b4d5bf79653d2cf3c6e87a55b251bb6894540b536c132a553989",
    RAW: "dd01134a0c0b3065e37dec64027de975c0e77e71c63e5721ac70004fff346fbf",
    TOK: "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa",
    ITEMS: "93b70fb1191f0f816ab62a14073bf9cfac25525f7535dfc8017bb82a25ffd65a",
    INDEX
    / "train420.jsonl": "5846328c4186fc44935d36b7ec96078e808802103c617f72cbd5caa5a0db5130",
    INDEX
    / "pairs.jsonl": "b832a1b70aa1fd1773b269f098df41d2ed88b2605701a47cc96313b1ebd4cf1c",
}


def source_hash():
    h = hashlib.sha256()
    for name in (
        "__init__.py",
        "__main__.py",
        "design.py",
        "choices.psv",
        "gpu.py",
        "audit.py",
    ):
        h.update((SRC / name).read_bytes())
    return h.hexdigest()
