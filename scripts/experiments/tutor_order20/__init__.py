"""Order-reversed replication of the locked teacher-card pruning controls."""

from pathlib import Path

from .. import tutor_prune20 as prune

ROOT = prune.d.O / "tutor_order20_20261220_r1"
SRC = Path(__file__).parent
