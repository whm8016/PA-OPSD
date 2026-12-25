"""Verify every receipt and both queue locks before a local reminder."""
import sys,time
from . import *
from .remote import device,uuid
from ..skill_evolution.transfer import call,host,opts
from ..tutor_loss20 import idle
from .train import paths
from .ablate import compare
def run(tag,name,address=None):
 hidden(); d=R/name; d.mkdir()
 dev=read(R/address/'status.json') if address else device
 uuid=dev['uuid']
 matching=[]
 for p in R.glob('*/launched.json'):
  job=p.parent
  if uuid not in read(p)['command']:continue
  ret=read(job/'returned.json')
  assert ret['source']==read(p)['remote']
  assert sha(job/'return.tar')==ret['archive'] and all(sha(job/k)==h for k,h in ret['files'].items())
  assert ret['exit']!=0 or (job/'verified.json').exists()
  matching.append(job.name)
 assert ('d_full01' if address else 'c_full01') in matching
 assert all(read(R/k/'device.json')['uuid']==uuid for k in matching)
 dump(d/'reviewed.json',dict(runs=matching,uuid=uuid,port=dev['port']))
 port=dev['port']
 options=opts+(['-o','HostKeyAlias=[gpu.example.invalid]:21592'] if address else [])
 cmd=f'''set -eu
test "$(nvidia-smi --query-gpu=uuid --format=csv,noheader)" = "{uuid}"
nvidia-smi --query-gpu=uuid,memory.used,utilization.gpu --format=csv,noheader,nounits
nvidia-smi --query-compute-apps=pid --format=csv,noheader
if command -v squeue >/dev/null; then squeue -h -u "$(whoami)" -o '%i'; fi
if command -v atq >/dev/null; then atq; fi
ps -u "$(whoami)" -o pid=,comm= | awk '$2 ~ /python|torchrun|accelerate|vllm|tmux|screen|queue|watch|flock/ {{print $1,$2}}'
flock -n "$HOME/opsd-bupt/experiment-{uuid}.lock" true
flock -n "$HOME/opsd-bupt/runs/.math_teacher_1218_{uuid}.lock" true'''
 for i in range(2):
  if i:time.sleep(6)
  v=call("ssh",*options,"-p",str(port),host,cmd).strip().splitlines()
  dump(d/f'check{i}.json',dict(at=time.time(),response=v,released=False))
  g,mem,u=v[0].split(',')
  if not (len(v)==1 and g==uuid and int(mem)<800 and int(u)==0):
   print('occupied',v);return
 idle.PORT=port
 idle.notify(d)
if __name__=='__main__':run(*sys.argv[1:])
