"""Frozen-student suffix repair from adjudicated training-only errors."""

from pathlib import Path
from ..tutor_critic20 import (
    BASE,
    C,
    DK,
    DRAFT,
    FIT,
    NOTES,
    O,
    PINS as K,
    dump,
    lines,
    read,
    rows,
    sha,
)
from ..tutor_evolve20 import BUNDLE, PIN, PINS as E

__all__ = [
    "BASE",
    "C",
    "DK",
    "DRAFT",
    "FIT",
    "NOTES",
    "BUNDLE",
    "PIN",
    "dump",
    "lines",
    "read",
    "rows",
    "sha",
]
SRC = Path(__file__).parent
R = O / "tutor_rewrite20_20261220_r1"
PINS = {
    **K,
    PIN: E[PIN],
    DRAFT: E[DRAFT],
    NOTES: "3ef71fa158dd67a0112ec903a1cba30db77206e893232a05f40354d8109532f0",
    C
    / "verified.json": "a64b6c6e0dc316955d9ed63f6afbfc9b48aca39b8e309e97ce54f98f329da1c8",
    C
    / "result/reviews.jsonl": "e133047b7e1e356c7688b5e231424d9f6bca33d6d089f0b2b51188369b150394",
    C
    / "result/probes.jsonl": "532ee7b947f22a4143906281c6afb3627242083258befbb1d04c225364eee876",
    SRC.parent
    / "tutor_critic20/panel.py": "c9607883c5c84b961ec6a6502debbabc09e4117b71e1b264e1c3329eeb253baa",
    SRC.parent
    / "tutor_feedback20/qualify.py": "2724b4afc6f4998a2633aca2f7331cef77d1a177412a27ef5c819586d7ca82b5",
    SRC.parent
    / "tutor_evolve20/lesson.py": "1ccce4134be3126f06de7b49e8c34538230ec49f8718a4fdb69a83d240c733a1",
}
