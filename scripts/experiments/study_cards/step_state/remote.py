"""Read-only availability check for the user's last registered instance."""
import os,ctypes,subprocess as sp
from .io import read,write,sha
from . import ROOT
from ...skill_evolution.transfer import call,opts,host

def run(out):
    last=ROOT.parent/'math_teacher_20261218_r1'
    expected='GPU-df175a1b-ba8e-3456-3838-91acdf131609'
    assert read(last/'handoff02/result.json')['release']=='unconfirmed'
    assert expected in read(last/'handshake06/access.json')['out']
    assert not ctypes.windll.kernel32.GetConsoleWindow() and host.endswith('@10.160.17.102')
    spec=dict(port=21647,expected=expected,console=False,updates=0,api=0,upload=False)
    write(out/'samples.json',spec)
    cmd='hostname; date -Is; nvidia-smi --query-gpu=uuid,name,memory.used,utilization.gpu --format=csv,noheader'
    r=call('ssh',*opts,'-o','HostKeyAlias=[10.160.17.102]:21592','-p','21647',host,cmd)
    write(out/'access.json',dict(output=r,same=expected in r))
    print(r)
    assert expected in r
