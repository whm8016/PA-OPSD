"""Paired, per-question cluster analysis without any new requests."""
from .common import *
import sys,statistics as st,numpy as np,csv
from collections import Counter,defaultdict
from ..dk_teacher128.grade import deck
out=Path(sys.argv[1]);r=out.parent
verified=read(r/'release01/verified.json')
full=rows(r/'release01/review.jsonl')
assert len(full)==140 and len(set(t['q'] for t in full))==92
sc,golds=deck.source();gold={q['_key']:sc._norm_text(q['content']) for q in golds}
keys=['history_score','strategy_score','coherence_score','comprehension_score']
metrics=[*keys,'mean','overall_score']
readouts={'retain':rows(CTRL/'generate/responses.jsonl'),'final':rows(r/'train01_formal/result/generate/responses.jsonl')}
inputs={'retain':rows(SRC['retain']),'final':rows(SRC['new'])}
scores={'retain':rows(BASELINE/'results.jsonl'),'final':rows(r/'score01/results.jsonl')}
orig=ROOT/'content01'
if (orig/'status.json').exists() and (ROOT/'full01_21647/transfer.json').exists():
    z=rows(ROOT/'full01_21647/result/responses.jsonl')
    grades=rows(orig/'all.jsonl')
    assert len(z)==len(grades)==280
    for k in ['old','new']:
        readouts[k]=[x for x in z if x['arm']==k]
        inputs[k]=rows(SRC[k])
        scores[k]=[item for x,item in zip(z,grades) if x['arm']==k]
for z in [BASELINE,orig,r/'score01']:
    if not (z/'config.json').exists():continue
    assert all(read(z/'config.json')[k]==v for k,v in read(BASELINE/'config.json').items() if k not in ['authorized','extra_cap'])
dump(out/'config.json',dict(entry=sha(Path(__file__)),seed=42,reps=20000,groups=list(scores),final=verified['adapter'],new_calls=0))
groups=defaultdict(list)
for i,t in enumerate(full):groups[t['q']].append(i)
sizes=np.array([len(v) for v in groups.values()])
index=np.random.default_rng(42).integers(len(groups),size=(20000,len(groups)))
def interval(a):
    v=np.array([sum(a[j] for j in g) for g in groups.values()])
    return np.quantile(v[index].sum(1)/sizes[index].sum(1),[.025,.975]).tolist()
summary={};pair={};per=[dict(i=i+1,id=z['id'],question=z['q']) for i,z in enumerate(full)]
for k,group in scores.items():
    values=[];length=[];limit=0;blank=0
    for i,(t,ans,item,x) in enumerate(zip(full,readouts[k],group,inputs[k],strict=True)):
        assert t['id']==ans['id']==x['id']==item['id']
        assert x['prediction']==ans['prediction']
        if k=='new':assert ans['prompt']==readouts['final'][i]['prompt']
        a=sc._norm_text(ans['content']);b=gold[t['id']]
        key=deck.bind(sc,a,b)
        assert a==item['pred'] and b==item['gold'] and key==item['key']
        res=item['result']
        assert not res or key==res['key']
        val=res.get('scores')
        if val:
            assert all(1<=val[q]<=5 for q in keys+['overall_score'])
            val=dict(val,mean=st.mean(val[q] for q in keys))
            values.append(val)
        length.append(len(ans['tokens']))
        blank+=not bool(a)
        capped=ans['tokens'][-1] not in (151645,151643)
        assert not capped or length[-1]==192
        limit+=capped
        per[i][k]=dict(scores=val,content=ans['content'],tokens=length[-1],limit=capped,prediction=ans['prediction'])
    summary[k]=dict(n=140,ok=len(values),empty=blank,capped=limit,length=st.mean(length),
       scores={q:st.mean(v[q] for v in values) for q in metrics} if values else {},
       bounds=[(sum(v['mean'] for v in values)+(140-len(values))*a)/140 for a in (1,5)])
for k in scores:
    if k=='final':continue
    if summary[k]['ok']<140 or summary['final']['ok']<140:continue
    pair[k]={}
    for target in metrics:
        delta=[q['final']['scores'][target]-q[k]['scores'][target] for q in per]
        pair[k][target]=dict(delta=st.mean(delta),ci=interval(delta),up=sum(v>0 for v in delta),flat=sum(v==0 for v in delta),down=sum(v<0 for v in delta))
save(out/'per_student.jsonl',per)
dump(out/'summary.json',dict(summary=summary,final_minus=pair))
print(summary)
print({k:v['mean'] for k,v in pair.items()})
