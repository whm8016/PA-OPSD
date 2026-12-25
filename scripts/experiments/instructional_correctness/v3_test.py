"""Headless IC unit tests for the project launch protocol."""
import sys,unittest
from .v3_input import Path,save,sha
if __name__=='__main__':
    out=Path(sys.argv[1])
    files=['test_instructional_correctness.py','test_ic_v2_triage.py','test_instructional_correctness_v3.py','test_sft_foundation23.py']
    suite=unittest.TestSuite([unittest.defaultTestLoader.discover('tests',pattern=n) for n in files])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    save(out/'status.json',dict(files={n:sha(Path('tests')/n) for n in files},n=result.testsRun,
        failed=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),ok=result.wasSuccessful(),
        source={p.name:sha(p) for p in Path(__file__).parent.glob('v3_*.py')}))
    assert result.wasSuccessful() and result.testsRun>=13 and not result.skipped
