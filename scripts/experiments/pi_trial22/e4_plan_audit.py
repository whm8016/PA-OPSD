from pathlib import Path
import csv,json,hashlib,sys
from collections import defaultdict,Counter
from statistics import mean
src=Path('outputs/pa_opsd/sft_foundation23_20261223_r1')
out=Path(sys.argv[1])
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(line) for line in p.read_text(encoding='utf8').splitlines()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):
 with (out/p).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=1)
def csvout(p,arr):
 with (out/p).open('x',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(arr)
pins=read(src/'index01/verified.json')['targets']
for t in ['auditLoss03/verified.json','compare03/summary.json','histCompare03/verified.json','outcome02/verified.json','pack02/verified.json','pairs01/verified.json']:
 assert sha(src/t)==pins[t]
full=src/'pack02/V4/train.jsonl'; small=src/'transfer01/M/train.jsonl'; dev=src/'pack02/V4/dev.jsonl'
assert sha(full)==read(src/'pack02/verified.json')['V4']['hashes']['train.jsonl']
assert sha(small)==read(src/'transfer01/verified.json')['M']['hashes']['train.jsonl']
assert sha(dev)==read(src/'pack02/verified.json')['V4']['hashes']['dev.jsonl']
fixed=read(src.parent/'pedagogical_planning/structure128_20261220_r1/data01/panel.json')['fit']
assert [e['id'] for e in rows(small)]==fixed and len(set(fixed))==128
assert set(fixed)<{x['id'] for x in rows(full)}
assert not {x['id'] for x in rows(full)}&{x['id'] for x in rows(dev)}
recap={}
for key,p in [('train420',full),('fit128',small),('dev140',dev)]:
 pool=defaultdict(lambda:defaultdict(list));mapping=[]
 for i,x in enumerate(rows(p),1):
  top,tail=x['public'][1]['content'].split('学情记录\n')
  now=top.splitlines()[1]
  hist=json.loads(tail.splitlines()[0])['可引用历史']
  counts=Counter(h.splitlines()[0] for h in hist)
  mapping.append([i,x['id'],now,x['prediction']])
  for pos,h in enumerate(hist,1):
   label=h[-2:]; old=h.splitlines()[0]
   if counts[old]>1:continue
   assert label in ('正确','错误')
   pool[(now,old)][label].append((i,pos,x['prediction']))
 csvout(key+'_ids.csv',[['行号','原始键','当前题','外置诊断']]+mapping)
 result=[];same=[];people=set();matched=set()
 for (q,old),bag in sorted(pool.items()):
  if len(bag)<2:continue
  for a in bag['正确']:
   for b in bag['错误']:
    assert a[0]!=b[0]
    result.append([q,old,*a,*b,int(a[-1]==b[-1])])
    people.update([a[0],b[0]])
    if a[-1]==b[-1]:same.append((q,old));matched.update([a[0],b[0]])
 csvout(key+'_pairs.csv',[['当前题','旧题','答对者行号','位置','诊断','答错者行号','位置','诊断','诊断一致']]+result)
 recap[key]=dict(n=len(mapping),input=sha(p),groups=sum(len(bag)==2 for bag in pool.values()),people=len(people),pairs=len(result),same_diag_groups=len(set(same)),same_diag_n=len(matched),same_diag_pairs=len(same))
ev=read(src/'auditLoss03/verified.json')['results']['V4']
sc=read(src/'compare03/summary.json')['runs']
data={};table=[['轮次','训练CE','开发CE','正文CE','Content','历史','策略','连贯','易懂','明确历史问题','另待定']]
for i,t in enumerate(['v4val01','v4cycle02e2','v4cycle02e3','v4cycle02e4'],1):
 k=t if i!=1 else 'v4_public'
 a=[x for x in rows(src/'auditLoss03'/(t+'.jsonl')) if x['split']=='dev']
 h=rows(src/'histCompare03'/(k+'.jsonl'))
 b=ev['dev']['snapshots'][t];c=sc[k]
 assert len(a)==len(h)==c['graded']==140 and all(u['id']==v['id'] and u['q']==v['q'] for u,v in zip(a,h))
 assert abs(mean(v['content'] for v in h)-c['mean'][-1])<1e-8 and abs(mean(u['ce'] for u in a)-b['ce'])<1e-8
 data[i]=[(u['id'],u['ce'],v['content']) for u,v in zip(a,h)]
 table.append([i,ev['train']['snapshots'][t]['ce'],b['ce'],b['core_ce'],c['mean'][-1],*c['mean'][:4],sum(z['label']=='E' for z in h),sum(z['label']=='U' for z in h)])
csvout('epochs.csv',table)
flow=Counter()
for (x,l,s),(y,m,t) in zip(data[2],data[4],strict=True):
 assert x==y
 flow[('CE+' if m>l else 'CE-' if m<l else 'CE=')+('Content+' if t>s else 'Content-' if t<s else 'Content=')]+=1
train=rows(src/'exposure01/V4.jsonl')
print('mixed',Counter(t['selected'] for t in train if t['candidate']=='both'))
for k,v in recap.items():print(k,v)
print(flow)
write('verified.json',dict(panels=recap,flow=flow,mixed=Counter(t['selected'] for t in train if t['candidate']=='both'),api=0,gpu=0,code=sha(Path(__file__)),scope='Natural pairs share current and old question IDs. Exclude repeated old IDs per card. Students can recur across pairs. Diagnostic only.'))
