from . import *
from .remote import queued,parent,status,uuid,validate
from ..core26.execute import files
from ..tutor_evolve20.lesson import engine
from . import probe
import shutil,re
def source(arm):
 m=files('p0' if arm=='p0' else 'b1')
 if arm=='p0':m['device_probe.py']=S/'probe.py'
 else:
  m['corelearn.py']=m['learn.py']
  m['learn.py']=S/'ablate.py'
 return m
def check(job):
 p=job/'payload';cfg=read(p/'bind.json');a=cfg['arm']
 assert all(sha(p/k)==h for k,h in cfg['sha'].items())
 assert all(sha(x)==cfg['sha'][k] for k,x in source(a).items())
 assert read(job/'returned.json')['exit']==0
 dst=job/'result';done=read(dst/'done.json')
 assert done['parent']==BASE and done['arm']==a and done['short']==cfg['short'] and done['api']==0
 if a=='p0':
  assert done['steps']==0 and done['initial']==done['final']
  xs=rows(p/'p0.jsonl')
  assert xs==rows(R/'points01/p0.jsonl')[:4 if cfg['short'] else 128]
  ys=rows(dst/'scores.jsonl')
  report=probe.verify(xs,ys,engine())
  if not cfg['short']:assert ys[:4]==rows(R/cfg['short_job']/'result/scores.jsonl')
  report.update(seconds=done['seconds'],sha=sha(dst/'scores.jsonl'),short=cfg['short'])
 else:
  from .ablate import verify
  report=verify(job)
 if not (job/'verified.json').exists():dump(job/'verified.json',report)
 assert read(job/'verified.json')==report
 return report
def send(ctl,arm,short,name,smoke=None):
 plan=validate()
 job=R/name;p=job/'payload'
 assert all(sha(R/'panel01'/k)==v for k,v in read(R/'panel01/verified.json')['files'].items())
 assert sha(R/'points01/p0.jsonl')==read(R/'points01/verified.json')['p0']
 if not short:assert check(R/smoke)['short']
 s=ctl.ship; dest=s.WHERE+'/'+name
 limit=7200
 cmd=f'env OPSD_EXPECTED_CARD={uuid} {s.PY} -B -u gpu.py {s.MODEL} {parent}'
 if not (job/'launched.json').exists():
  assert not job.exists()
  p.mkdir(parents=True)
  for k,v in source(arm).items():
   shutil.copyfile(v,p/k)
   if k.endswith('.py'):compile(v.read_text('utf8'),k,'exec')
  for k in (['p0'] if arm=='p0' else ['fit','dev']):
   xs=rows(R/('points01' if k=='p0' else 'panel01')/(k+'.jsonl'))
   assert [x['id'] for x in xs]==plan['dev' if k=='dev' else 'fit']
   if short:xs=xs[:4]
   lines(p/(k+'.jsonl'),xs)
  dump(p/'bind.json',dict(arm=arm,short=short,short_job=smoke,budget=plan['budget'],parent=BASE,uuid=uuid,
       plan=sha(R/'plan.json'),sha={f.name:sha(f) for f in p.iterdir()}))
  dump(job/'device.json',dict(**status(ctl),bind=sha(p/'bind.json'),uuid=uuid))
  s.ssh(s.identity()+f'test ! -e {dest}')
  assert queued(job,p,cmd,limit,wait_card=uuid)==dest
 launch=read(job/'launched.json')
 assert launch['command']==cmd and launch['remote']==dest and launch['sha']==sha(job/'send.tgz')
 assert read(job/'device.json')['bind']==sha(p/'bind.json')
 print(name,'submitted',flush=True)
 if not (job/'returned.json').exists():s.collect(job,dest,limit+14900)
 print(name,check(job),flush=True)
def run(ctl,tag):
 op,n=tag[:-2],tag[-2:]
 assert n.isdigit()
 if op=='probe':
  send(ctl,'p0',True,'p0_short'+n)
  send(ctl,'p0',False,'p0_full'+n,'p0_short'+n)
 elif op=='idle':
  dump(R/(tag+'.json'),status(ctl))
 else:
  from .train import pipeline
  pipeline(ctl,tag)
