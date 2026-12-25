from . import *
from ..core26 import remote as old
from ..core26.remote import queued,parent,status
from ..dk_teacher128.remote import connect
import sys
device=read(R/'device.json')
uuid=device['uuid']
def validate():
 a=read(R/'plan.json')
 assert all(sha(f)==h for f,h in a['sources'].items())
 assert a['parent']==BASE
 return a
def main(op,tag):
 hidden()
 old.R,old.HERE,old.PORT,old.UUID,old.verify_plan=R,S,device['port'],uuid,validate
 if op=='access':old.check(tag)
 else:
  receipt=read(R/'access01/verified.json')
  assert receipt['plan']==sha(R/'plan.json') and receipt['start']==sha(S/'start.py') and receipt['uuid']==uuid
  ctl=old.session()
  from .jobs import run
  run(ctl,tag)
if __name__=='__main__':main(*sys.argv[1:])
