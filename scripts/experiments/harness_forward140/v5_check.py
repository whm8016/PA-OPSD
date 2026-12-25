"""Replay public candidates. Load annotations only once the messages are locked."""
from .common import PUBLIC,NEW,rows,save,dump,sha,read,records,HERE
from .v5_run import V,R
from ..history_retrieval420.v5_candidate import Harness,transform,vis,order,validate
from collections import Counter
from pathlib import Path
import sys,json
out=Path(sys.argv[1]); data={x['sample_id']:x for x in rows(PUBLIC)}
pack=V/'pack01/v4'
assert len(data)==560
h=Harness(NEW/'bundle')
inputs=[PUBLIC,NEW/'bundle/binding.json',NEW/'train.jsonl',NEW/'dev.jsonl',pack/'sft420.jsonl',pack/'dev.jsonl',Path(__file__)]
dump(out/'config.json',dict(source={str(p):sha(p) for p in inputs},protocol=h.protocol,api=0,gpu=0))
manifests={}
for split,n in [('train',420),('dev',140)]:
    base={x['id']:x for x in rows(NEW/f'{split}.jsonl')}
    assert len(base)==n and sha(NEW/f'{split}.jsonl')==read(NEW/'status.json')[split]
    original=rows(pack/('sft420.jsonl' if split=='train' else 'dev.jsonl'))
    logs=[];result=[]
    for i,t in enumerate(original,1):
        r=base[t['id']];row=data[t['id']];public=validate(row)
        assert r['public']==t['public'] and r['protocol']==h.v4.protocol
        new=transform(row,r)
        if split=='dev':
            actual=h.predict(row)
            for field in ('public','id','protocol','main','support','positions','decision','prediction'):
                assert actual[field]==new[field],(i,field)
        assert new['prediction']==t['prediction'] and new['public'][0]==t['public'][0]
        if split=='train':assert new['fold']==r['fold']
        assert new['protocol']==h.protocol
        a,b,c=vis.parse(new['public']);a0,b0,c0=vis.parse(r['public'])
        assert a==a0 and c==c0
        assert all(v==b[k] for k,v in b0.items() if k not in {vis.HIST,vis.MAIN,vis.REL,vis.HINT,vis.TIED,vis.POS})
        now=public['question_info'];prior=public['history_info'];pos=new['positions']
        assert len(prior)==199 and len(pos)==len(set(pos))<=6 and len(new['main'])<=2
        assert b[vis.HIST]==[prior[j-1] for j in pos] and b[vis.POS]==pos
        assert b[vis.TIED]==[j for j in pos if order.time_of(prior[j-1])==order.time_of(now)]
        assert all(order.qid(now)!=order.qid(prior[j-1]) for j in pos)
        assert 'content' not in new
        assert (new['decision']=='unchanged')==(new['public']==t['public'])
        if new['main'] and r['main']:assert new['main'][0]==r['main'][0]
        if new['decision']!='unchanged':
            for mode in ['recall','veto']:
                test=transform(row,r,mode)
                assert (test['public']==new['public'])==(mode==('recall' if new['decision'].startswith('cross') else 'veto'))
        if split=='train':assert set(r['positions'])<=set(pos)
        result.append(new)
        if i%70==0:print('verified',split,i)
    assert len(result)==n
    save(out/f'{split}.jsonl',result)
    manifests[split]=sha(out/f'{split}.jsonl')
dump(out/'frozen.json',manifests)
stats={}
for split in ['train','dev']:
    ref={x['id']:x for x in rows(NEW.parent/f'final_audit01/{split}.jsonl')}
    c=Counter();changed=[]
    for i,x in enumerate(rows(out/f'{split}.jsonl'),1):
        y=ref[x['id']];hist=records(x);q=[order.qid(t) for t in hist]
        g=set(y['ref']);missing=set(y['needed'])-set(hist)
        assert not missing
        c.update(n=1,events=len(q),needed=len(y['needed']),empty=not q,hit=len(set(q)&g),first=bool(g&set(q[:1])),all=bool(g and g<=set(q)),changed=x['decision']!='unchanged')
        c[x['decision']]+=1
        if x['decision']!='unchanged':
            changed.append(dict(i=i,id=x['id'],current=y['current'],decision=x['decision'],prev=y['selected'],new=hist,ref=y['ref'],needed=y['needed']))
    stats[split]=c;save(out/f'changed_{split}.jsonl',changed)
dump(out/'status.json',stats);print(stats)
