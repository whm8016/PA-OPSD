from . import *
from ..skill_evolution.transfer import call,opts,host
import sys,re
hidden()
port=int(sys.argv[1])
dest=R/sys.argv[2]
dest.mkdir()
cmd='hostname; date -Is; nvidia-smi --query-gpu=uuid,name,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits; nvidia-smi --query-compute-apps=pid --format=csv,noheader; df -h "$HOME"'
s=call('ssh',*opts,'-o','HostKeyAlias=[gpu.example.invalid]:21592','-p',str(port),host,cmd)
print(s)
uuid=re.search('GPU-[0-9a-f-]{36}',s)[0]
assert uuid!=read(R/'device.json')['uuid']
dump(dest/'status.json',dict(port=port,host=host,uuid=uuid,output=s))
