"""Independent claim tallies and paired uncertainty. No external service or inference."""
import sys,re
from pathlib import Path
from collections import Counter
from .common import read,rows,sha,dump,save,B,records
import numpy as np
from statistics import mean
r=Path(sys.argv[1]).parent;out=Path(sys.argv[1]);s=r/'stream01';v=B/'teaching_v4_sft420_20261223_r1'
assert read(s/'status.json')['receipt']
original=rows(v/'history01/annotated.jsonl')
stud={(i,'full'):(z['code'],z['note']) for i,z in enumerate(original,1)}
arms=['full','first','main','candidate']
mk={}
for t in 'ABC':
    for line in (r/f'review{t}/marks.txt').read_text('utf-8-sig').splitlines():
        if not line.strip():continue
        key,code,*why=line.split(None,2);assert key not in mk
        mk[key]=(code,why[0] if why else '')
data={}
for j in range(10,141,10):
    for t in rows(s/f'block{j}.jsonl'):data[t['i'],t['arm']]=t
    for item in rows(s/f'key{j}.jsonl'):
        label=mk.pop(item['label'])
        for a in item['arms']:
            i=item['i'];assert (i,a) not in stud
            if data[i,a]['reuse']=='full':
                assert data[i,a]['public']==data[i,'full']['public'] and data[i,a]['tokens']==data[i,'full']['tokens']
                stud[i,a]=stud[i,'full']
            else:stud[i,a]=label
assert not mk and len(stud)==420
patch={int(t.split()[0]):tuple(t.split(None,2)[1:]) for t in (r/'reviewDelta/marks.txt').read_text('utf8').splitlines()}
for i,(x,y) in enumerate(zip(rows(r/'candidate02/dev.jsonl'),rows(r/'delta02/answers.jsonl'),strict=True),1):
    assert x['id']==y['id']==original[i-1]['id']
    data[i,'candidate']={**y,**x,'stopped':y['tokens'][-1] in (151643,151645)}
    if y['source']=='baseline':
        assert data[i,'full']['public']==x['public']
        stud[i,'candidate']=stud[i,'full']
    else:stud[i,'candidate']=patch.pop(i)
assert not patch
facts=[];tallies={}
for a in arms:
    c=Counter()
    for i in range(1,141):
        z=data[i,a];code,note=stud[i,a];ref=records(z)
        target=[ref[int(s)-1] for s in re.findall('[1-6]',code)]
        bad=bool(set(code)&set('RPQXTMCK'))
        uncertain='U' in code and not bad
        support=not bad and not uncertain and code[0]=='H'
        neg=any(u.endswith('错误') for u in target)
        counts=dict(risk=int(bad),unknown=int(uncertain),supported=int(support),cited=int(code[0]=='H'),negative_visible=int(any(t.endswith('错误') for t in ref)),
                    negative_referenced=int(neg),negative_supported=int(support and neg),strict=int(bool(set('RX')&set(code))),
                    truncated=int(not z['stopped']),direct=int('D' in code),tokens=len(z['tokens']),prompt=len(z['prompt']))
        c.update(counts)
        facts.append(dict(i=i,arm=a,id=z['id'],qid=original[i-1]['q'],code=code,note=note,**counts))
    tallies[a]=dict(c)
save(out/'per_student.jsonl',facts)
rng=np.random.default_rng(42);q,idx=np.unique([str(z['q']) for z in original],return_inverse=True)
sel=rng.integers(len(q),size=(20000,len(q)));den=np.bincount(idx)[sel].sum(axis=1)
pairs={}
for a in arms[1:]:
    pairs[a]={}
    for k in ['risk','strict','supported','unknown','negative_supported','cited']:
        x=np.array([t[k] for t in facts if t['arm']==a])-np.array([t[k] for t in facts if t['arm']=='full'])
        boot=np.bincount(idx,weights=x)[sel].sum(axis=1)/den
        pairs[a][k]=dict(delta=x.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),up=(np.flatnonzero(x>0)+1).tolist(),down=(np.flatnonzero(x<0)+1).tolist())
dump(out/'config.json',dict(code=sha(Path(__file__)),stream=sha(s/'status.json'),labels={k:sha(r/f'review{k}/marks.txt') for k in ['A','B','C','Delta']},baseline=sha(v/'history01/annotated.jsonl'),seed=42,repeats=20000,clusters=len(q),gpu=0,api=0))
dump(out/'status.json',dict(total=tallies,paired=pairs))
for a in arms:print(a,tallies[a],pairs.get(a,{}).get('risk'))
