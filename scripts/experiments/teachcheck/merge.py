"""Consolidate verified split-device artifacts when the original single-card owner yields."""
from . import *
from .train import paths
from .ablate import compare
from .jobs import check
from .watch import await_run
import time,psutil,subprocess,sys
def launch(*a):
 proc=subprocess.run([sys.executable,'-B','-X','utf8','-m',__package__+'.start',*a],creationflags=subprocess.CREATE_NO_WINDOW,
                       capture_output=True,stdin=subprocess.DEVNULL,check=True)
 print(proc.stdout.decode(),flush=True)
def run(tag,pid1,pid2,watcher):
 hidden()
 short,full=paths(tag)
 assert read(R/'dual01/short.json')['identical']
 # D's GPU owner and C's GPU owner cannot collect one another's jobs.
 assert read(full['C']/'device.json')['uuid']!=read(full['D']/'device.json')['uuid']
 while not all((x/'verified.json').exists() for x in full.values()):
  for k,pid in [('C',pid1),('D',pid2)]:
   if not psutil.pid_exists(int(pid)) and not (full[k]/'verified.json').exists():raise RuntimeError('check '+k)
  time.sleep(10)
 for name in full.values():check(name)
 gate=R/tag/'full.json'
 val=compare(full,short)
 for _ in range(18):
  if gate.exists() or not psutil.pid_exists(int(pid1)):break
  time.sleep(2)
 if not gate.exists():
  assert not psutil.pid_exists(int(pid1))
  for _ in range(25):
   if not psutil.pid_exists(int(watcher)):break
   time.sleep(1)
  assert not psutil.pid_exists(int(watcher))
  dump(gate,val)
  launch('idle',tag,'idle01')
  launch('grade',tag,'grade01')
 assert read(gate)==val
 launch('idle',tag,'idle02','address04')
 print('merged',val['cd_changed'])
if __name__=='__main__':run(*sys.argv[1:])
