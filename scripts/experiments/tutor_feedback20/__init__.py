"""Feedback from the student's current draft, with a fixed LongTutor teacher."""

from pathlib import Path

from ..dk_teacher128 import BASE, O, PANEL, R as DK, dump, lines, read, rows, sha

__all__ = ["BASE", "O", "PANEL", "DK", "dump", "lines", "read", "rows", "sha"]

R = O / "tutor_feedback20_20261220_r1"
SRC = Path(__file__).parent
PIN = O / "citation_prefix_20261216_r2/package01/pin/base_verification.json"
BUNDLE = DK / "joint01/payload"
ADAPTER = O / "grounded_opd_bupt_20261215_r1/uniform/adapter"
JOINT = "d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0"
ANCHOR = O / "gold_evidence_first/opd_variants/anchor/tokenizer.json"
RAW = O / "gold_evidence_first/inputs_v1"
INPUTS = {
    DK
    / "plan.json": "626058f7b73300b3c91e01652465018b5a03402db867873867cbdeeeba38d033",
    PANEL: "6b9a8ee41a4de3d38c22afc970d298b7d1864a1c2053e341bdbca14d51c4ae26",
    BUNDLE
    / "fit.jsonl": "ac77f64176672b7b0a3d46a0bd4b9c6a80815cd0e00d2a7d968a6b6c3db91052",
    BUNDLE
    / "dev.jsonl": "5ac382f5906b83d551c0e038fd10d2f3d3c80b30788237a106696a24546c449d",
    BUNDLE
    / "code.zip": "96fbf5f22f58e283a5bf548a74d67ee10787d9e5c5b5911250ccde732c363d7e",
    PIN: "d2493f50fca8ed8a398598ba2031c639e4d4f0bf86477464537691956a44adc1",
    DK
    / "joint01/result/rollouts.jsonl": "cd5355b1e099cdaadc85a5ae91f52921307c1fba56836a1433a19bcb88bee193",
    DK
    / "joint01/result/responses.jsonl": "a0f0b96d4696870f8ab69b4932c862f8b98f3124122a7d17787e146fe7d06931",
    DK
    / "feedback.jsonl": "4b8a805d388bf0e92fc011da8cabfa1a11c37b1382bb234b54c0d550f75a1b25",
    DK
    / "feedback_source.jsonl": "cdbaa0cc183b5163fe332faa1f0f8e875fa6f5a628585d7bf4dc6d29b22b39eb",
    DK
    / "draft.jsonl": "70b1149810ce4e934501f3d1aa3974691f833c32b729a725280a29e666749eae",
    ANCHOR: "9c5ae00e602b8860cbd784ba82a8aa14e8feecec692e7076590d014d7b7fdafa",
    RAW
    / "sft_legacy.jsonl": "153e86df76d96731db8ec34e0c5c2b06fc2b8d82ae40bb5ec2c1e098e1a79e89",
    RAW
    / "dev_prompts.jsonl": "7ca529fc271f60a28202f8066f5c9640e500dade24d609f635a4e017ce3b722c",
}
