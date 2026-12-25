"""Train-only LongTutor leave-one-stem-out evidence, with no autonomous GPU activity."""

from pathlib import Path
from ..dk_teacher128 import O, BASE, R as DK, dump, lines, sha, read, rows
from ..tutor_feedback20.core import digest

__all__ = ["O", "BASE", "DK", "dump", "lines", "sha", "read", "rows", "digest"]
R = O / "tutor_evolve20_20261220_r1"
SRC = Path(__file__).parent
BUNDLE = DK / "joint01/payload"
C = O / "tutor_feedback20_20261220_r1/review_audit02"
D = O / "tutor_harness20_20261220_r1"
CSV = SRC.parent / "tutor_harness20"
PIN = O / "citation_prefix_20261216_r2/package01/pin/base_verification.json"
ANCHOR = O / "gold_evidence_first/opd_variants/anchor/tokenizer.json"
GPU = SRC.parent / "tutor_feedback20/gpu.py"
IDS = "accee7247e418ff9e44147dd14e9037679abae083cff63803cd2cd1ffe9466df"
PINS = {
    BUNDLE
    / "fit.jsonl": "ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
    DK
    / "joint01/result/rollouts.jsonl": "cd5355b1e099cdaadc85a5ae91f52921307c1fba56836a1433a19bcb88bee193",
    DK
    / "draft01/result/draft.jsonl": "e7bac47bd8b7b4d5bf79653d2cf3c6e87a55b251bb6894540b536c132a553989",
    DK
    / "feedback_source.jsonl": "cdbaa0cc183b5163fe332faa1f0f8e875fa6f5a628585d7bf4dc6d29b22b39eb",
    DK
    / "evolution_candidates.json": "3b847c05e078c2576706a2862045087d54e0ffe5cf8d5d05d8791f5a48a59798",
    C
    / "by_person.jsonl": "090d1a2ed6df735d3e8a9b16766af06c36c98d9b9404ede1bf43a54730b757c8",
    D
    / "refs01/fit.jsonl": "d6583fd255f08e3580df3ea0b46e5a3b48a4361839ee57ad991c5fef28ce182d",
    D
    / "probe01/panel.jsonl": "237dbe74702770612981ff414ea740a758d8b6670ec8bd89c53a6f0fd4fd0cd9",
    CSV
    / "choices.psv": "fa2ccb30f3bb9afb041cca0018eb201b742c81f344c6ac668cd3dbacb096182b",
    CSV
    / "observed.psv": "9bace7e3c1f57f7f16a4af2fc19d6c4d434bdede83ba7c3d5138bc66ff7efaa4",
    BUNDLE
    / "code.zip": "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
    PIN: "d2493f50fca8ed8a398598ba2031c639e4d4f0bf86477464537691956a44adc1",
    ANCHOR: "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa",
    GPU: "62cd273128508d02ab1e0f3c6103bc6725d79da1ce9a451aa1bf5d8628c24144",
}
