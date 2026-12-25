"""Summarize provenance, not target correctness. Never used to label a generated response."""
from .common import *
from collections import Counter
import sys
V4=B/'teaching_v4_sft420_20261223_r1'
def run(out):
    old=CTRL;new=V4/'train01_formal/result';p=NEW.parent/'final_audit01'
    z=read(V4/'release01/verified.json')
    assert sha(old/'adapter/adapter_model.safetensors')==PIN
    assert sha(new/'adapter/adapter_model.safetensors')==z['adapter']!=PIN
    assert z['protocol']==read(ROOT/'freeze01/config.json')['new']
    data=[p/'train.jsonl',p/'sft420.jsonl',LIVE/'pack02/retain/sft420.jsonl',old/'rollouts.jsonl',new/'rollouts.jsonl',
        old/'config.json',new/'config.json',old/'generate/config.json',new/'generate/config.json',old/'receipt.json',new/'receipt.json',
        ROOT/'freeze01/local.jsonl',new/'generate/responses.jsonl']
    dump(out/'config.json',dict(inputs={str(f):sha(f) for f in data},source=sha(Path(__file__)),api=0,gpu=0))
    sup={x['id']:x for x in rows(data[0])}
    targets=[{x['id']:x for x in rows(f)} for f in data[1:3]]
    assert len(sup)==420
    train=[read(f/'config.json') for f in [old,new]]
    gen=[read(f/'generate/config.json') for f in [old,new]]
    for k in ('arm','seed','init_seed','lr','batch','code','base','mode','ids','dev'):assert train[0][k]==train[1][k],k
    for k in ('base_revision','greedy','max_new_tokens','batch_size'):assert gen[0][k]==gen[1][k],k
    assert gen[0]['adapter_sha256']==PIN and gen[1]['adapter_sha256']==z['adapter']
    assert gen[1]['greedy'] and gen[1]['max_new_tokens']==192 and gen[1]['batch_size']==1
    for f in [old,new]:
        assert read(f/'receipt.json')['updates']==105
    counts=Counter();tr=[]
    for a,b in zip(rows(data[3]),rows(data[4]),strict=True):
        k=a['id']
        assert k==b['id'] and targets[0][k]['content']==targets[1][k]['content']
        assert a['response']==b['response']==targets[0][k]['content']+'<|im_end|>'
        assert a['tokens']==b['tokens'] and a['tokens'][-1]==151645 and 151645 not in a['tokens'][:-1]
        facts=sup[k]['needed'];outcome=set()
        for claim in facts:
            assert all(claim in records(t[k]) for t in targets)
            outcome.add(claim.split('结果: ')[-1])
        assert outcome<={'正确','错误'}
        label='both' if len(outcome)==2 else 'only_correct' if '正确' in outcome else 'only_incorrect' if outcome else 'none'
        counts.update(n=1,tokens=len(a['tokens']),facts=len(facts),salute=int(a['response'].strip().startswith('小同学')),
            prompt_changed=int(a['prompt']!=b['prompt']),diagnosis_changed=int(targets[0][k]['prediction']!=targets[1][k]['prediction']))
        counts[label]+=1
        tr.append(dict(id=k,category=label,evidence=facts,length=len(a['tokens']),target=a['response']))
    assert len(set(x['id'] for x in tr))==counts['n']==420 and counts['tokens']==69574
    dev=0
    for f,y in zip(rows(data[-2]),rows(data[-1]),strict=True):
        assert y['id']==f['id'] and y['prediction']==f['arms']['new']['prediction'] and y['prompt']==f['arms']['new']['prompt']
        assert y['id'] not in sup
        dev+=1
    assert dev==140
    save(out/'training.jsonl',tr)
    dump(out/'status.json',dict(counts=counts,paired_new_dev=dev,old=PIN,retrained=z['adapter'],
        seed=train[0]['seed'],init_seed=train[0]['init_seed'],lr=train[0]['lr'],batch=train[0]['batch'],updates=105,
        caveat='Training evidence markers are inherited, not a new adjudication. Same targets, changed training inputs.'))
    print(dict(counts))
if __name__=='__main__':run(Path(sys.argv[1]))
