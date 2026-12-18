"""Archive focused and existing regression tests in the same offline supervisor."""
import shutil
from pathlib import Path
from ..math_teacher.tests import run as previous
from .io import lines
def run(out):
    lines(out/'samples.jsonl',[{'scope':'offline tests','api':0}])
    previous(out,'math_teacher_1218','step_state_1218')
