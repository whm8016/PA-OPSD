"""Non-invasive resource check. PID 1 age does not establish the billing deadline."""
import ctypes
from .access import storage,snapshot,ssh,identity
from .common import *
def run(out):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    lines(out/'samples.jsonl',[])
    a=snapshot()
    d=ssh(identity()+r"""
date -Is
ps -p 1 -o etimes=,comm=
df -Pk "$HOME/opsd-bupt" | awk 'END{print $2,$4,$5}'
""")
    report=dict(schedule=d,snapshot=a,storage=storage(),mode='read only',steps=0,api=0)
    write(out/'report.json',report)
    print(d,report['storage'],a['idle'])
