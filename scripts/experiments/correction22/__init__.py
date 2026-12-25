"""LongTutor first-error feedback on the actual student prefix."""
from pathlib import Path
from ..tutor_loss20 import O, P, BASE, DK, UUID, PORT, dump, read, rows, lines, sha, hidden
from ..paper21 import R as PREV
from ..dk_teacher128 import PANEL, card, qid, header

R = O / "correction22_20261220_r1"
SRC = Path(__file__).parent
DESIGN = O / "correction_design_20261220_r1"
ACCESS = "access01" if PORT == 21647 else "access02"
ARMS = {"ce": (1., 0.), "kl": (0., 1.), "mix": (.5, .5)}
REVIEW_CAP, JUDGE_CAP = 436, 480


def transport():
    from ..tutor_loss20 import remote, batch
    if not getattr(remote, "_c22", False):
        remote.R = batch.R = R
        original = remote.bind
        remote.bind = batch.bind = lambda where=R: original(where)
        remote._c22 = True
    return remote, batch
