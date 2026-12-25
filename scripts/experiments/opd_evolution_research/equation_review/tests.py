from .common import *
import subprocess as sp, sys, shutil
def run(out):
    f=Path("tests/test_equation_review_1218.py")
    shutil.copyfile(f,out/f.name)
    lines(out/"samples.jsonl",[dict(path=str(f),sha=sha(f),api=0)])
    p=sp.run([sys.executable,"-B","-X","utf8","-m","pytest","-q","-p","no:cacheprovider",str(f)],stdout=sp.PIPE,stderr=sp.STDOUT,
        creationflags=getattr(sp,"CREATE_NO_WINDOW",0))
    (out/"tests.log").write_bytes(p.stdout)
    print(p.stdout.decode('utf8','replace')[-800:])
    assert p.returncode==0
    write(out/"verified.json",dict(passed=True,api=0,sha=sha(f)))
