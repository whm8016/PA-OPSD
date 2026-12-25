"""Non-recurring follow-up after full local verification of four arms."""
from . import *
import time,psutil,sys,subprocess,os
def follow(tag,pid,i):
 hidden()
 while not (R/tag/'full.json').exists():
  if not psutil.pid_exists(int(pid)):raise RuntimeError('training ended before validation')
  time.sleep(15)
 from .train import paths
 from .ablate import compare
 short,full=paths(tag)
 assert compare(full,short)==read(R/tag/'full.json')
 assert all(read(p/'returned.json')['exit']==0 for p in full.values())
 for module in ['idle','grade']:
  proc=subprocess.run([sys.executable,'-B','-X','utf8','-m',__package__+'.start',module,tag,module+i],stdin=subprocess.DEVNULL,
                   creationflags=subprocess.CREATE_NO_WINDOW,capture_output=True)
  print(module,proc.returncode,proc.stdout.decode(),flush=True)
  if proc.returncode:print(proc.stderr.decode(),flush=True)
if __name__=='__main__':follow(*sys.argv[1:])
