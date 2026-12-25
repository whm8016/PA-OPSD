from pathlib import Path
from .common import sha,dump
import sys,unittest
out=Path(sys.argv[1])
suite=unittest.defaultTestLoader.discover('tests',pattern='test_harness_v5.py')
dump(out/'config.json',dict(tests=sha(Path('tests/test_harness_v5.py')),cases=[z.id() for a in suite for b in a for z in b],gpu=0,api=0))
result=unittest.TextTestRunner(verbosity=2).run(suite)
dump(out/'status.json',dict(n=result.testsRun,success=result.wasSuccessful()))
assert result.testsRun>=9 and result.wasSuccessful()
