"""Frozen LongTutor Content gateway, one ledger for four arms. Reuse exact paired inputs."""
from . import *
from .train import paths
from ..dk_teacher128.grade import execute,bind,budget,last,deck
from .ablate import compare
import time,random,sys
from collections import Counter
from ..tutor_repair.task import status,facts
from ..equal420.score import DIMENSIONS
import numpy as np
D=R/'content01'
ledger=D/'calls'
def inputs(tag,sc,refs):
 short,full=paths(tag)
 assert read(R/tag/'full.json')==compare(full,short)
 dev=rows(R/'panel01/dev.jsonl')
 assert [x['id'] for x in dev]==[x['_key'] for x in refs]
 arms={a:bind(a,sc,refs,job=p,directory=D,loader=lambda:(None,dev)) for a,p in full.items()}
 unique={}
 owners={}
 for i,x in enumerate(dev):
  for a in arms:
   j=arms[a][i]
   key=(x['id'],j['key'])
   owners[a,i]=unique.setdefault(key,j)
 return arms,owners
def summarize(tag,dest):
 sc,refs=deck.source()
 arms,owners=inputs(tag,sc,refs)
 dev=rows(R/'panel01/dev.jsonl')
 short,full=paths(tag)
 results={a:rows(p/'result/responses.jsonl') for a,p in full.items()}
 data=[]; usage=Counter()
 for i,x in enumerate(dev):
  row=dict(id=x['id'],qid=facts(x)[0],i=i+1)
  for a in arms:
   j=owners[a,i];r=results[a][i]
   raw=last(j,ledger);s=raw.get('scores')
   assert not raw or raw['key']==j['key']
   check=status(x,r['content'])
   row[a]=dict(content=r['content'],n=len(r['tokens']),stop=r['stop'],score=sum(s[k] for k in DIMENSIONS)/4 if s else None,
    raw=raw,safe=check['safe'],cited=not check['silent'],outside=check['outside'])
  data.append(row)
 for f in ledger.glob('*.json'):
  usage.update({k:v for k,v in (read(f).get('usage') or {}).items() if type(v)==int})
 q,idx=np.unique([x['qid'] for x in data],return_inverse=True)
 assert len(q)==92 and len(data)==140
 w=np.array([np.bincount(x,minlength=92) for x in np.random.default_rng(42).integers(92,size=(20000,92))])[:,idx]
 scores={};summary={};pairs={}
 for a in arms:
  rr=[x[a] for x in data];s=scores[a]=np.array([x['score'] for x in rr],dtype=float)
  summary[a]=dict(n=140,valid=int(np.isfinite(s).sum()),observed=float(np.nanmean(s)) if np.isfinite(s).any() else None,
   bounds=[float(np.nan_to_num(s,nan=k).mean()) for k in [1.,5.]],
   dimensions={k:float(np.mean([x['raw']['scores'][k] for x in rr if x['score'] is not None])) if np.isfinite(s).any() else None for k in DIMENSIONS},
   safe=sum(x['safe'] for x in rr),cited=sum(x['cited'] for x in rr),outside=sum(x['outside'] for x in rr),length=sum(x['n'] for x in rr)/140,
   truncated=sum(not x['stop'] for x in rr))
 for a,b in ['CA','CB','CD','BA','DA']:
  u,v=scores[a],scores[b];d=u-v
  lo,hi=[np.nan_to_num(u,nan=j)-np.nan_to_num(v,nan=k) for j,k in [(1.,5.),(5.,1.)]]
  for i in range(140):
   if owners[a,i]['key']==owners[b,i]['key']:lo[i]=hi[i]=0.
  pairs[a+b]=dict(valid=int(np.isfinite(d).sum()),denom=140,win=int(sum(d>0)),tie=int(sum(d==0)),loss=int(sum(d<0)),
   observed=float(np.nanmean(d)) if np.isfinite(d).any() else None,bounds=[lo.mean(),hi.mean()],
   ci=[np.quantile((w@z)/w.sum(1),f) for z,f in [(lo,.025),(hi,.975)]])
 total,retries=budget(ledger)
 blind=len(list(R.glob('blind*/calls/*.claim')))
 assert total+blind<=1000
 report=dict(arms=summary,pairs=pairs,requests=total,retries=retries,prior_blind=blind,usage=dict(usage),config=read(D/'config.json'),seed=42,clusters=92,n_boot=20000)
 lines(dest/'paired.jsonl',data)
 dump(dest/'summary.json',report)
 print(report)
def grade(tag,run):
 hidden()
 import psutil
 for path in R.glob("overlap*/started.json"):
  while not (path.parent/'done.json').exists() and psutil.pid_exists(read(path)['pid']):
   time.sleep(15)
 dest=R/run;dest.mkdir()
 assert len(list(R.glob('blind*/calls/*.claim')))<=180
 def batches(sc,refs):
  _,owners=inputs(tag,sc,refs)
  order=list({j['slot']:j for j in owners.values()}.values())
  random.Random(42).shuffle(order)
  lines(dest/'order.jsonl',order)
  return [('abcd',order)]
 execute(D,820,260,batches)
 summarize(tag,dest)
if __name__=='__main__':grade(*sys.argv[1:])
