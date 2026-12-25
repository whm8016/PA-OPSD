"""Unit tests and offline service sanity checks, logged as a separate run."""
from .common import *
import unittest,io
def run(out):
    pkg=PROJECT/'tests'
    paths=sorted(pkg.glob('test_pedagogical_planning*.py'))
    assert paths
    for f in paths:shutil.copyfile(f,out/f.name)
    suite=unittest.defaultTestLoader.discover(str(pkg),pattern='test_pedagogical_planning*.py')
    tests=[str(t) for s in suite for cls in s for t in cls]
    dump(out/'samples.jsonl',[dict(test=x) for x in tests])
    result=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
    assert result.wasSuccessful() and len(tests)==result.testsRun>=6
    write(out/'verified.json',dict(passed=result.testsRun,skipped=len(result.skipped),api=0))
