"""Strictly previous out-of-card retrieval, with labels read only after ranking."""

from pathlib import Path

from ..dk_teacher128 import PANEL, O
from ..dk_teacher128 import R as WRITING

SRC = Path(__file__).parent
ROOT = O / "tutor_retrieval20_20261220_r1"
DATA = O / "gold_evidence_first/inputs_v1"
STATIC = O / "student_state_research/20261218_r1/handoff03/release/items.jsonl"
SPLITS = ("fit", "dev")
CARDS = {s: WRITING / (s + ".jsonl") for s in SPLITS}
RAW = {"fit": DATA / "sft_memory_first.jsonl", "dev": DATA / "dev_prompts.jsonl"}
METHODS = ("recent", "tags", "bm25", "alternating", "formula")
PINS = {
    PANEL: "6b9a8ee41a4de3d38c22afc970d298b7d1864a1c2053e341bdbca14d51c4ae26",
    STATIC: "022f8a418edeb3a13136e5e6a356470f101bef307fa67dbc5ebfc09bd756c913",
    CARDS["fit"]: "a216e36a53f477519dab37d211715f41775dba9a507b3c6baaab0641bf5ae8a8",
    CARDS["dev"]: "5ac382f5906b83d551c0e038fd10d2f3d3c80b30788237a106696a24546c449d",
    RAW["fit"]: "dd01134a0c0b3065e37dec64027de975c0e77e71c63e5721ac70004fff346fbf",
    RAW["dev"]: "7ca529fc271f60a28202f8066f5c9640e500dade24d609f635a4e017ce3b722c",
    Path(
        "scripts/experiments/opd_evolver/conditional_memory.py"
    ): "bba95da47bbf5a7cec335af96b473969a8b6ee29c2cea138a7007aa292e4dd5e",
    Path(
        "scripts/experiments/opd_evolver/method_retrieval.py"
    ): "a579575bff239cfac4467da74d8a4023eec08d89d169948c9a031497fb25d5e3",
    Path(
        "scripts/experiments/diagnoser_evidence/evidence.py"
    ): "2b9c70875d170bdc9d96d616b9e88131fccda74e657cbba9761e66c3cffd5b7e",
}
