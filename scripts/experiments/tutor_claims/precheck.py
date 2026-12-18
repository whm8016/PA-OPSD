"""Rebuild the exact four-cell inputs from the original 199 records and verify token boundaries."""
from pathlib import Path
from collections import Counter
from itertools import chain
import json,sys
from ..study_cards.classifier_content import unpack
from ..tutor_repair import task
from .blocks import group_examples
from transformers import AutoTokenizer

def tokenizer():
    path=Path('.codex_tmp/directed_evidence_tokenizer_20261211')
    assert task.digest(path/'tokenizer.json')=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    assert task.digest(path/'tokenizer_config.json')=='5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583'
    return AutoTokenizer.from_pretrained(path,local_files_only=True)

def ids(tok,msg):
    return tok.encode(tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True),add_special_tokens=False)

def run(o,out):
    out.mkdir()
    tok=tokenizer()
    panel=o/'cross01'
    source=o.parent/'gold_evidence_first/inputs_v1'
    old=o.parent/'tutor_repair_20261216_r1'
    manifest=task.read(panel/'manifest.json')
    for f,sha in manifest['files'].items():assert task.digest(panel/f)==sha
    for f,sha in manifest['sources'].items():assert task.digest(o.parent/f)==sha
    train_bank=task.rows(o.parent/'grounded_opd_bupt_20261215_r1/panel01/inputs/sft420.jsonl')
    raw={x['sample_id']:unpack(x) for n in ['sft_legacy','dev_prompts'] for x in task.rows(source/(n+'.jsonl'))}
    originals=task.rows(panel/'original.jsonl')
    base=task.rows(old/'content/start/responses.jsonl')
    for x,y in zip(originals,base,strict=True):
        assert x['id']==y['id'] and ids(tok,x['public'])==y['prompt']
    public={x['id']:x for x in originals+train_bank}
    check=Counter()
    allq=set()
    alls=set()
    trained=set()
    dev=set()
    for group in ['smoke','admit','gate','r1','r2','r3','dev']:
        incoming=task.rows(panel/(group+'.jsonl'))
        sq=set()
        ss=set()
        for block in incoming:
            oldsets=[]
            for x in block['cases']:
                cur,h,_=task.split(x)
                real,logs=raw[x['id']]
                assert len(logs)==199 and cur==real
                orig=public[x['id']]
                q,c,t=task.split(orig)
                assert x['prediction']==orig['prediction'] and q==cur and t==task.split(x)[2]
                assert {**h,task.H:0}=={**c,task.H:0}
                sq.add(task.q(real))
                ss.add(x['id'].split('||')[0])
                avail=[task.q(t) for t in logs]
                oldsets.append([task.q(t) for t in h[task.H]])
                assert len(h[task.H])==2
                for v in h[task.H]:
                    assert v in logs and avail.count(task.q(v))==1 and task.date(v)<task.date(real)
                    (dev if group=='dev' else trained).add(task.q(v))
            assert oldsets[0]==oldsets[1]
            examples=[]
            for rev,phrase in [(False,'fit'),(False,'held'),(True,'held')]:
                cells=group_examples(block,phrase,rev,task,tok,ids)
                assert all(c['canonical'] for c in cells)
                for c in cells:
                    assert len(c['prefix'])>0 and len(c['prompt'])+len(c['prefix'])+192<32768
                    check['sequence']+=1
                    check['longest']=max(check['longest'],len(c['prompt']))
                    check['target_tokens']+=len(c['target'])
                examples.append(cells)
            for z,b in zip(examples[1],examples[2]):
                assert z['prompt']!=b['prompt'] and {**z,'prompt':None}=={**b,'prompt':None}
            check['blocks']+=1
            if check['blocks']==1:task.write(out/'sample.json',examples)
        assert not sq&allq and not ss&alls
        allq.update(sq)
        alls.update(ss)
        print(group,len(incoming),len(sq),len(ss),flush=True)
    assert not trained&dev and not (trained|dev)&allq
    task.write(out/'ok.json',dict(students=len(alls),questions=len(allq),training_old=len(trained),dev_old=len(dev),
        original_ids_checked=len(base),**check))
    print(check)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
