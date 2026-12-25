from .common import *
import sys,unittest
out=Path(sys.argv[1]);nam='test_harness_forward140.py'
dump(out/'config.json',dict(files={f.name:sha(f) for f in (Path('tests')/nam,HERE/'paired_metrics.py',HERE/'checks.py')},gpu=0,api=0))
s=unittest.defaultTestLoader.discover('tests',pattern=nam)
r=unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(s)
dump(out/'status.json',dict(total=r.testsRun,errors=len(r.errors),failures=len(r.failures)))
assert r.wasSuccessful() and r.testsRun==4
