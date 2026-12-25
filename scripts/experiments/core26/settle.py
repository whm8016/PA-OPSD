"""Explicitly enter only the revised Content job with the cumulative receipt."""
import sys
from . import R,hidden
from .prior import SECOND
from .grading import online

if __name__=='__main__':
    hidden()
    assert R==SECOND
    online(*sys.argv[1:])
