"""Supplementary first-answer audit; one masked model reader per answer."""
from . import *
from .train import paths
from ..tutor_repair.task import facts
import sys,re,numpy as np
def audit(dest):
 d=R/'devread01'
 meta=read(d/'readme.json')
 _,full=paths('train01')
 assert all(sha(f/'result/responses.jsonl')==meta['source'][k] for k,f in full.items())
 dev=rows(R/'panel01/dev.jsonl')
 ans={k:rows(f/'result/responses.jsonl') for k,f in full.items()}
 keys=rows(d/'assignment.jsonl')
 docs=[]
 for i in range(1,4):
  a=read(d/f'labels{i}.json');items=rows(d/f'part{i}.jsonl')
  assert set(a)=={str(x['n']) for x in items}
  for x in items:
   n=x['n'];y=keys[n-1];t=dev[n-1]
   assert y['n']==n and t['public'][1]['content']==x['x'] and y['id']==t['id']
   s=a[str(n)].split()
   assert len(s)==4 and all(re.fullmatch('[01]{4}',c) for c in s)
   assert [ans[k][n-1]['content'] for k in y['order']]==x['texts']
   docs.append(dict(n=n,id=t['id'],qid=facts(t)[0],reviewer=i,**dict(zip(y['order'],s))))
 docs.sort(key=lambda x:x['n'])
 assert [v['n'] for v in docs]==list(range(1,141))
 q,idx=np.unique([v['qid'] for v in docs],return_inverse=True)
 assert len(q)==92
 counts=np.array([np.bincount(i,minlength=92) for i in np.random.default_rng(42).integers(92,size=(20000,92))])[:,idx]
 arr={k:np.array([list(map(int,x[k])) for x in docs]) for k in 'ABCD'}
 pairs={}
 for k,l in ('CA','CB','CD','BA'):
  dif=arr[k]-arr[l]
  rates=(counts@dif)/counts.sum(axis=1,keepdims=True)
  pairs[k+l]=dict(difference=dif.mean(0).tolist(),ci=np.quantile(rates,[.025,.975],axis=0).tolist())
 summary=dict(n=140,order=['undocumented','math_error','final_answer','unknown_math'],counts={k:v.sum(0).tolist() for k,v in arr.items()},pairs=pairs,api=0)
 dest.mkdir()
 lines(dest/'records.jsonl',docs)
 dump(dest/'summary.json',summary)
 print(summary['counts'])
if __name__=='__main__':audit(R/sys.argv[1])
