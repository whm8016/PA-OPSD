"""Independent masked check of exactly the same changed branches. No remote calls."""
from . import *
from .blind import result,summarize,build
import json,sys
def main(tag):
 d=R/'secondread01'
 jobs=build('p0_full01')
 assert jobs==rows(R/'blind01/jobs.jsonl')
 vv={}
 for i in range(1,4):
  parts=rows(d/f'part{i}.jsonl')
  u=read(d/f'votes{i}.json')
  assert set(u)=={str(x['n']) for x in parts} and set(u).isdisjoint(vv)
  for x in parts:
   j=jobs[x['n']-1]
   assert x['public']==j['public'] and x['options']==j['options']
   assert set(result(json.dumps(u[str(x['n'])])))==set(x['options'])
  vv.update(u)
 assert len(vv)==sum(bool(j['options']) for j in jobs)
 dest=R/tag;dest.mkdir()
 for k,x in vv.items():dump(dest/f'{int(k):03}.json',x)
 summarize(dest,jobs)
if __name__=='__main__':main(sys.argv[1])
