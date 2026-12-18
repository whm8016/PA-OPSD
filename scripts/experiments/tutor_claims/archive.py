"""Align exact deployed contexts. Never submit text or load grader credentials."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
from ..tutor_repair.task import read, rows, digest, write, add, split, q, date, REF, H, facts
from ..study_cards.classifier_content import unpack

FAMILIES = {
'bridge_opd_20261213_r3':'fixed online repeat',
'grounded_opd_bupt_20261215_r1':'route uniform',
'grounded_replication_20261216_r1':'joint314 sft314',
'matched420_bupt_20261215_r1':'neutral420 sft420',
'plan_a_55053_20261215_r1':'epi420 grpo sft vanilla',
'tutor_loop_20261215_r1':'sft_control skill',
'tutor_repair_20261216_r1/content':'fixed live start',
'warm420_bupt_20261215_r1':'neutral420 sft420'}
KEYS='judge endpoint gold scorer upstream temperature thinking max_tokens'.split()

def run(root,out):
    out.mkdir()
    prev=root/'tutor_repair_20261216_r1'
    cfg=read(prev/'content/start/evaluation/config.json')
    dev=[r['A'] for r in rows(prev/'panel02/dev.jsonl')]
    records=rows(root/'gold_evidence_first/inputs_v1/dev_prompts.jsonl')
    ref=rows(prev/'content/start/responses.jsonl')
    assert len(ref)==140
    history=[]
    for x,y,r in zip(dev,records,ref,strict=True):
        assert x['id']==y['sample_id']==r['id']
        cur,h=unpack(y)
        assert len(h)==199 and cur==split(x)[0]
        history.append((cur,h))
    files={}
    resp={}
    statuses=Counter()
    for folder,arms in FAMILIES.items():
        for arm in arms.split():
            d=root/folder/arm/'evaluation'
            c=read(d/'config.json')
            assert all(c[k]==cfg[k] for k in KEYS),d
            file=Path(c['paths'][arm])
            assert digest(file)==c['sha256'][arm]
            raw=rows(file)
            scores=[s for s in rows(d/'scores.jsonl') if s['arm']==arm]
            mp={x['id']:x for x in scores}
            assert len(mp)==len(scores) and set(mp)<=set(c['ids'])
            path=folder+'/'+arm
            files[path]=dict(n=len(scores),source=str(file.relative_to(root.resolve())),response=digest(file),grades=digest(d/'scores.jsonl'),config=digest(d/'config.json'))
            for i,(x,y) in enumerate(zip(raw,ref,strict=True)):
                assert all(x[k]==y[k] for k in ['prompt','prediction','id'])
                key=(x['id'],x['content'])
                if key not in resp:resp[key]=dict(i=i+1,id=x['id'],qid=q(history[i][0]),text=x['content'],sources=[])
                resp[key]['sources'].append(dict(path=path,score=mp.get(x['id'])))
    import random
    order=list(resp.values())
    random.Random(121617).shuffle(order)
    masked=[]
    for j,t in enumerate(order,1):
        i=t['i']-1
        cur,h=history[i]
        counts=Counter(q(u) for u in h)
        _,g,b=facts(dev[i])
        t['row']=j
        t['mentions']=[]
        for m in REF.finditer(t['text']):
            old=m[1]
            if old==q(cur):continue
            past=[u for u in h if q(u)==old and date(u)<date(cur)]
            state='unseen' if not counts[old] else 'ambiguous' if counts[old]!=1 or len(past)!=1 else 'right' if past[0].endswith('正确') else 'wrong'
            if state=='wrong':assert past[0].endswith('错误')
            in_card=old in g|b
            statuses[state]+=1
            entry=dict(old=old,state=state,in_card=in_card,pos=m.start(),number=len(t['mentions']))
            t['mentions'].append(entry)
            if state=='wrong':
                masked.append(dict(row=j,num=entry['number'],line=t['text'][max(0,m.start()-55):m.start()]+'【本条】'+t['text'][m.end():m.end()+65]))
        add(out/'responses.jsonl',t)
    for r in masked:add(out/'inspect.jsonl',r)
    summary=dict(protocol={k:cfg[k] for k in KEYS},sources=files,unique=len(order),mentions=statuses,
                 wrong_rows=len(set(x['row'] for x in masked)),scored=sum(any(s['score'] for s in x['sources']) for x in order))
    write(out/'summary.json',summary)
    print(summary['unique'],summary['scored'],statuses,summary['wrong_rows'])
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
