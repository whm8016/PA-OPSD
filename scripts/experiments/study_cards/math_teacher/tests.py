"""Run offline CPU tests with fixed paths, code copy and log."""
import os
import sys
import shutil
from pathlib import Path
import subprocess as sp
from ...tutor_repair.task import write,digest


def run(out,*extra):
    stems=["bridge_opd","grounded_opd","tutor_repair","time_boundary_transfer","math_state_1218",*extra]
    paths=[Path("tests")/f"test_{p}.py" for p in stems]
    for p in paths:
        shutil.copy2(p,out/p.name)
    cmd=[sys.executable,"-B","-X","utf8","-m","pytest","-q","-p","no:cacheprovider",*map(str,paths)]
    write(out/"tests.json",dict(argv=cmd,files={str(p):digest(p) for p in paths}))
    with (out/"tests.log").open("xb") as fp:
        rc=sp.run(cmd,env=dict(os.environ,PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"),
                  creationflags=getattr(sp,"CREATE_NO_WINDOW",0),stdout=fp,stderr=sp.STDOUT).returncode
    print((out/"tests.log").read_text("utf8",errors="replace")[-1000:])
    assert rc==0
