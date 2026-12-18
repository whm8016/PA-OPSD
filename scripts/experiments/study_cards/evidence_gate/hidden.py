"""Launch local scoring without a console. The child also verifies it has no window."""
import subprocess as sp,sys,time
from pathlib import Path
if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['--content-273-no-retry'],['--window'])
    if sys.argv[1]=='--window':
        command=['-c','import ctypes; assert not ctypes.windll.kernel32.GetConsoleWindow(); print("no console")']
    else:
        command=['-m','scripts.experiments.study_cards.evidence_gate.grade',*sys.argv[1:]]
    root=Path('outputs/pa_opsd/evidence_gate_20261216_r1')
    with (root/('grade_worker_'+str(time.time_ns())+'.log')).open('x',encoding='utf8') as f:
        rc=sp.run([sys.executable,'-X','utf8','-u',*command],creationflags=sp.CREATE_NO_WINDOW,stdout=f,stderr=sp.STDOUT).returncode
        print('exit',rc,file=f)
    sys.exit(rc)
