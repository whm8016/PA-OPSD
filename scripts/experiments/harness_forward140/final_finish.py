"""Continue verification and create the local training release after the checksummed transfer."""
from .common import *
import sys,time,runpy
out=Path(sys.argv[1]);r=out.parent
dump(out/'wait.json',dict(verified='train01_formal/checked.json',entry=sha(Path(__file__))))
while not (r/'queue01/exit.txt').exists():
    time.sleep(10)
assert (r/'queue01/exit.txt').read_text().strip()=='0'
sys.argv=[sys.argv[0],str(out),'formal']
runpy.run_module(__package__+'.final_verify',run_name='__main__')
