"""Isolated local test invocation, preserving failures."""
import sys,unittest,importlib.util,inspect
from .common import *
def run(out):
    path=Path('tests/test_opd_evolution_1218.py')
    (out/'checks.py').write_bytes(path.read_bytes())
    spec=importlib.util.spec_from_file_location('checks',out/'checks.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    suite=unittest.defaultTestLoader.loadTestsFromModule(mod)
    lines(out/'samples.jsonl',[dict(test=t.id()) for cls in suite for t in cls])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful() and not result.skipped
    write(out/'summary.json',dict(api=0,probe='CPU toy model',source=sha(path),passed=result.testsRun))
