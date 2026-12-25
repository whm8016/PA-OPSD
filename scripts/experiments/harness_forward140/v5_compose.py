"""Post hoc projection check. Reuse a prior response only on exact per-student token matches."""
from .common import PUBLIC,NEW,rows,save,dump,sha,read,records
from .v5_run import V,R
from ..history_retrieval420.v5_candidate import Harness,transform
from pathlib import Path
from transformers import AutoTokenizer
from ..study_cards.content_opsd import ids
from collections import Counter
import sys
out=Path(sys.argv[1]);src=R/'candidate02';delta=R/sys.argv[2]
tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
h=Harness(NEW/'bundle','candidate','first')
raw={z['sample_id']:z for z in rows(PUBLIC)}
base=rows(R/'pack01/all.jsonl')
baseline=[t for j in range(10,141,10) for t in rows(R/f'stream01/block{j}.jsonl') if t['arm']=='first']
extra=rows(delta/'answers.jsonl')
assert sha(delta/'answers.jsonl')==read(delta/'verified.json')['checksum'] and read(R/'stream01/status.json')['receipt']
claims={(z['i'],z['arm']):z for z in rows(R/'claims01/per_student.jsonl')}
dump(out/'config.json',dict(post_hoc=True,code=sha(Path(__file__)),protocol=h.protocol,api=0,gpu=0,delta=sha(delta/'verified.json'),pack=sha(R/'pack01/all.jsonl')))
stats={}
for part in ['train','dev']:
    old={t['id']:t for t in rows(NEW/f'{part}.jsonl')}
    source=rows(src/f'{part}.jsonl')
    material=[]
    for i,ref in enumerate(source,1):
        sid=ref['id'];v4=old[sid]
        z=transform(raw[sid],v4,'candidate','first')
        assert z['protocol']==h.protocol and z['prediction']==v4['prediction'] and len(z['positions'])<=1
        if part=='dev':
            now=h.predict(raw[sid]);assert now['public']==z['public'] and now['id']==sid
        material.append(z)
    save(out/f'{part}.jsonl',material)
    annotations={t['id']:t for t in rows(NEW.parent/f'final_audit01/{part}.jsonl')}
    c=Counter();joined=[]
    for i,z in enumerate(material,1):
        s=annotations[z['id']];a=records(z);qs={v.split(']')[0][1:] for v in a}
        lost=set(s['needed'])-set(a)
        c.update(n=1,lost_instances=bool(lost),lost_events=len(lost),empty=not a,hit=len(qs&set(s['ref'])))
        if part=='train':
            joined.append(dict(i=i,id=z['id'],missing=sorted(lost)))
            continue
        u=baseline[i-1];v=extra[i-1]
        assert z['id']==u['id']==v['id']
        if z['public']==u['public']:arm='first';y=u
        else:
            assert z['public']==source[i-1]['public']
            arm='candidate';y=v
        assert ids(tok,z['public'])==y['prompt']
        m=claims[i,arm]
        c.update({k:m[k] for k in ['risk','unknown','supported','cited','negative_visible','negative_supported','tokens','truncated']})
        c[arm]+=1
        joined.append(dict(i=i,id=z['id'],source=arm,answer=y['content'],mark=m['code']))
    save(out/f'{part}_links.jsonl',joined)
    stats[part]=c
dump(out/'status.json',stats);print(stats)
