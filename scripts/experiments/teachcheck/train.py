"""Begin only after the masked zero-update review on all 128 drafts."""
import time
from . import *
from .jobs import send,check
from .ablate import compare
def paths(tag):
 d=read(R/tag/'schedule.json')
 return [{k:R/v for k,v in d[phase].items()} for phase in ('short','full')]
def pipeline(ctl,tag):
 d=R/tag;d.mkdir(exist_ok=True)
 if not (d/'schedule.json').exists():
  assert tag.startswith('train')
  dump(d/'schedule.json',{phase:{k:k.lower()+'_'+phase+tag[-2:] for k in 'ABCD'} for phase in ('short','full')})
 # Require complete blind coverage for changing branches before training.
 # The slower, independent network ratings run to completion in their own ledger.
 proof=read(R/'second_summary01/summary.json')
 assert proof['people']==128 and proof['requests']==0 and proof['voted']==proof['needs']==91
 assert len(list(R.glob('blind*/calls/*.claim')))<=180
 assert check(R/'p0_full01')['n']==128
 shorts,fulls=paths(tag)
 for isshort,group in [(True,shorts),(False,fulls)]:
  for k,job in group.items():
   # A verified second-card handoff is collected by its own owner.
   if k=='D' and not isshort and (job/'launched.json').exists():
    for _ in range(500):
     if (job/'verified.json').exists():break
     if (job/'returned.json').exists() and read(job/'returned.json')['exit']!=0:
      raise RuntimeError('D returned a failure')
     time.sleep(15)
    if not (job/'verified.json').exists():raise TimeoutError(job)
   if not (job/'verified.json').exists():
    send(ctl,k,isshort,job.name,None if isshort else shorts[k].name)
   assert check(job)['arm']==k
  gate=d/('short.json' if isshort else 'full.json')
  result=compare(group,None if isshort else shorts)
  if not gate.exists():dump(gate,result)
  assert read(gate)==result
  print('accepted all four',gate,flush=True)
