"""Local, source-blind reply-level review of the frozen E2 training complement."""

from pathlib import Path

from ..tutor_admission20 import O, digest, dump, lines, read, rows, sha
from ..tutor_admission20 import R as ADMIT

SRC = Path(__file__).parent
ROOT = O / "tutor_admission_review20_20261220_r1"
__all__ = ["ADMIT", "ROOT", "SRC", "digest", "dump", "lines", "read", "rows", "sha"]
