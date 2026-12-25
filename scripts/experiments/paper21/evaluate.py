"""Single writer for the evaluation ledger. Stops at a bounded timeout or failed verification."""
import time,sys,re
from . import R,read,hidden
from .evidence import pack
from .score import stage
from .claims import build
def wait(arm):
    end=time.monotonic()+4*3600
    while not list(R.glob(arm+'_fit[0-9][0-9]/verified.json')):
        assert time.monotonic()<end
        time.sleep(10)
if __name__=='__main__':
    hidden()
    for arg in sys.argv[1:]:
        tag,*arms=arg.split(',')
        assert re.fullmatch(r'[0-9]{2}',tag)
        for arm in arms:
            assert re.fullmatch('[a-z_]+',arm)
            wait(arm)
        print('ready',tag,arms,flush=True)
        pack('math'+tag,arms)
        if 'jointdk' in arms:build('history'+tag,'math'+tag,'jointdk')
        if tag[0]!='9':stage('eval'+tag,arms,True)
