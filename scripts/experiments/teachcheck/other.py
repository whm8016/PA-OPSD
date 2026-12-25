"""A second SSH endpoint must reproduce the original short batch before accepting D."""
from . import *
from . import jobs
from .remote import old,validate,status
from ..skill_evolution import transfer
from ..core26 import remote
from unittest.mock import patch
import subprocess,ctypes,sys,os
def main(tag,attempt):
 hidden()
 dev=read(R/tag/'status.json')
 port=dev['port'];uid=dev['uuid']
 assert uid!=read(R/'device.json')['uuid'] and dev['host']==transfer.host
 assert not (R/'d_full01').exists()
 old.R,old.HERE,old.PORT,old.UUID,old.verify_plan=R,S,port,uid,validate
 jobs.uuid=uid
 if port!=21647:transfer.opts.extend(['-o','HostKeyAlias=[gpu.example.invalid]:21592'])
 d=R/('dual'+attempt);d.mkdir()
 calls=[]
 original=subprocess.run
 def trace(cmd,*a,**kw):
  if Path(cmd[0]).stem in ('ssh','scp'):
   assert kw['creationflags'] & subprocess.CREATE_NO_WINDOW
   assert not ctypes.windll.kernel32.GetConsoleWindow()
   calls.append(cmd[0])
  return original(cmd,*a,**kw)
 with patch.object(subprocess,'run',trace):
  ctl=old.session()
  info=status(ctl)
 assert set(calls)=={'ssh','scp'}
 assert rows(R/'access.jsonl')[-1]['uuid']==uid
 assert sha(R/'echo0.json')==sha(R/'plan.json')
 dump(d/'access.json',dict(**info,calls=calls,device=dev,plan=sha(R/'plan.json'),source=sha(__file__)))
 assert not info['queue'] and uid in info['info']
 short='d_dualshort'+attempt
 jobs.send(ctl,'D',True,short)
 new,ref=[R/t for t in (short,'d_short01')]
 a,b=[jobs.check(j) for j in (new,ref)]
 assert all(a[k]==b[k] for k in ['step1','init','sha','ce_tokens','kl_tokens'])
 assert rows(new/'result/rollouts.jsonl')==rows(ref/'result/rollouts.jsonl')
 dump(d/'short.json',dict(identical=True,digest=sha(new/'verified.json'),source=sha(ref/'verified.json')))
 assert not (R/'d_full01').exists()
 jobs.send(ctl,'D',False,'d_full01',short)
 print('verified D on second device')
if __name__=='__main__':main(*sys.argv[1:])
