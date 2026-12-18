"""Offline, matched teacher probes. Keeps the earlier experiments immutable."""
from pathlib import Path

DIR = Path(__file__).resolve().parent
ROOT = Path("outputs/pa_opsd/math_teacher_20261218_r1")
PRIOR = ROOT.parent / "math_state_20261218_r1"
SEED = 1218
