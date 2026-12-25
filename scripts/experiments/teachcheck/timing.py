"""Post-hoc literal wording and visible timestamps. Not a full semantic error detector."""
from . import *
from .train import paths
from ..tutor_repair.task import split,q,date
from ..tutor_evolve20.lesson import engine,prompt
import sys,re,datetime
def run(dest):
 dest.mkdir()
 _,full=paths('train01')
 base=R.parent/'matched420_bupt_20261215_r1/sft420/generate/responses.jsonl'
 src={'parent':base,**{k:v/'result/responses.jsonl' for k,v in full.items()}}
 dev=rows(R/'panel01/dev.jsonl')
 allrows=[];summary={}
 for k,f in src.items():
  group=[]
  for i,(a,x) in enumerate(zip(rows(f),dev,strict=True)):
   assert a['id']==x['id'] and a['prompt']==prompt(x['public']) and a['prediction']==x['prediction']
   s=a['content'];cur,h,_=split(x)
   hit=re.search(r'刚才[^。！？；，\n\[\]]{0,14}\[(\d+)\]',s)
   cited=hit[1] if hit and hit[1]!=q(cur) else None
   old=[t for t in h['可引用历史'] if q(t)==cited]
   hours=(datetime.datetime.fromisoformat(date(cur))-max(datetime.datetime.fromisoformat(date(t)) for t in old)).total_seconds()/3600 if old else None
   group.append(dict(i=i+1,arm=k,id=a['id'],qid=q(cur),literal='刚才' in s,opening=s.startswith('小同学，刚才'),
                     cited=cited,hours=hours,old_24=hours is not None and hours>=24,phrase=hit[0] if hit else None))
  allrows.extend(group)
  summary[k]=dict(n=len(group),literal=sum(x['literal'] for x in group),opening=sum(x['opening'] for x in group),
         with_id=sum(x['cited'] is not None for x in group),matched=sum(x['hours'] is not None for x in group),
         old_24=sum(x['old_24'] for x in group),sha=sha(f))
 fit=rows(R/'panel01/fit.jsonl')
 z=rows(R/'p0_full01/result/scores.jsonl')
 summary['fit']=dict(n=len(fit),demo_any=sum('刚才' in x['content'] for x in fit),demo_opening=sum(x['content'].startswith('小同学，刚才') for x in fit),
  draft_any=sum('刚才' in x['response'] for x in z),history_top1={k:sum(engine().decode([x['probes']['history']['variants'][k]['candidate']])=='刚才' for x in z) for k in 'ABC'})
 lines(dest/'by_person.jsonl',allrows)
 dump(dest/'summary.json',summary)
 print(summary)
if __name__=='__main__':run(R/sys.argv[1])
