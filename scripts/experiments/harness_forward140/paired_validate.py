"""Verify readout, independently replay public prompts, with no grading and no new GPU."""
from .common import *
from ..history_retrieval420.teaching import Harness as New
from ..history_retrieval420.evidence_card import Harness as Old,inspect
from ..history_retrieval420.live import cc,fields
from ..study_cards.content_opsd import ids
from transformers import AutoTokenizer
import sys
from collections import Counter
def run(out):
    f=ROOT/'freeze01'
    manifest=read(f/'status.json')
    cfg=read(f/'config.json')
    assert all(sha(f/k)==v for k,v in manifest['hashes'].items())
    for name,p in SRC.items():assert sha(p)==cfg['sources'][name]
    dump(out/'config.json',dict(entry=sha(Path(__file__)),inputs=manifest['hashes'],api=0,gpu=0))
    models={'old':Old(OLD/'bundle'),'new':New(NEW/'bundle')}
    raw=rows(PUBLIC)[420:]
    orig={name:rows(p) for name,p in SRC.items()}
    tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    checks=[];stats=Counter()
    for j,(row,local) in enumerate(zip(raw,rows(f/'local.jsonl'),strict=True)):
        cur,h=cc.unpack(row)
        z=dict(id=local['id'],i=j+1,current=cur,qid=fields(cur)['qid'],versions={})
        for name in SRC:
            src=orig[name][j]
            if name!='retain':
                replay=models[name].predict(row)
                assert replay['public']==src['public'] and replay['positions']==src['positions']
                assert replay['protocol']==src['protocol'] and replay['prediction']==src['prediction']
                pos=src['positions']
            else:
                pos=[h.index(r)+1 for r in records(src)]
            entries=[h[idx-1] for idx in pos]
            assert entries==records(src)
            assert ids(tok,src['public'])==local['arms'][name]['prompt']
            z['versions'][name]=dict(positions=pos,card=entries,prompt_len=len(local['arms'][name]['prompt']),
               prediction=src['prediction'],tied=sum(fields(v)['date']==fields(cur)['date'] for v in entries))
            stats[name+'_max_prompt']=max(stats[name+'_max_prompt'],z['versions'][name]['prompt_len'])
            stats[name+'_n']+=1
        a=z['versions']['old']['positions'];b=z['versions']['new']['positions']
        z['group']='identical' if a==b else 'reordered' if set(a)==set(b) else 'changed'
        z['first_changed']=a[:1]!=b[:1]
        stats[z['group']]+=1
        stats['first_changed']+=z['first_changed']
        checks.append(z)
        if (j+1)%20==0:print('live',j+1)
    save(out/'requests.jsonl',checks)
    dump(out/'status.json',dict(stats=stats,sha=sha(out/'requests.jsonl')))
    print(stats)
if __name__=='__main__':run(Path(sys.argv[1]))
