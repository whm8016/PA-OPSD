"""Independently audit frozen pilot-to-formal arms before revealing or scoring any development draft."""
from .common import *
from tokenizers import Tokenizer
def run(out,folder,check):
    p=F/folder
    gate=load(pin('decision_gate01'))
    assert gate['accepted'] and gate['freeze']==sha(C/'dev_policy.jsonl')
    assert load(pin('decision_dry01'))['api']==0
    assert load(legacy(folder,'verified.json'))==load(legacy(check,'verified.json'))
    z=load(p/'verified.json');r=load(p/'returned.json')
    assert z['pass'] and z['diag']['n']==140 and z['diag']['correct']==111 and z['api']==z['updates']==0
    assert z['sha']==r['archive']==sha(p/'return.tar') and not r['exit']
    assert all(sha(p/key)==v for key,v in r['files'].items())
    pilot=F/'teach_smoke03'
    s=load(p/'payload/spec.json');old=load(pilot/'payload/spec.json')
    assert s['mode']=='full' and old['mode']=='smoke' and s['fixed']==old['fixed']
    spec=s['fixed'];cfg=load(p/'result/config.json')
    assert spec['files']['teach_gpu.py']==sha(SRC/'teach_control.py')
    assert (spec['limit'],spec['batch'],spec['greedy'],spec['seed'])==(192,4,True,1218)
    assert spec['old']==sha(ORIGINAL/'generate/responses.jsonl')
    assert cfg['revision']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert cfg['adapter']==spec['adapter']==sha(ORIGINAL/'adapter/adapter_model.safetensors')
    assert cfg['loaded']>0 and cfg['training']==False
    assert spec['base']['tokenizer.json']==sha(TOKENIZER)
    tok=Tokenizer.from_file(str(TOKENIZER))
    items=frozen();baseline=model_data()
    summaries=[];denoms={}
    for arm in ARMS:
        if arm=='original':
            msgs=rows(C/'dev.jsonl');answers=baseline
        else:
            file='dev_'+arm+'.jsonl'
            msgs=rows(C/file)
            answers=rows(p/'result'/file)
            assert answers[:4]==rows(pilot/'result'/file)
            assert sha(p/'payload'/file)==sha(C/file)
        assert len(answers)==len(msgs)==140
        group=[]
        for j,(a,t,x,src) in enumerate(zip(msgs,answers,items,baseline,strict=True)):
            assert t['prediction']==a['prediction']==x['prediction']==src['prediction']
            assert t['id']==a['id']==x['id']==src['id'] and t['prompt']==public_ids(tok,a['public'])
            ids=t['tokens'];pre=t.get('prefix',[])
            assert len(ids)<=192 and not any(i in (151643,151645) for i in ids[:-1])
            assert t['content']==tok.decode(ids,skip_special_tokens=True)
            if arm!='original':
                assert pre==tok.encode(spec['prefix'][arm],add_special_tokens=False).ids and len(pre)==5
                assert pre+t['generated']==ids and len(t['generated'])<=187
            stop=bool(ids) and ids[-1] in (151643,151645)
            assert not ids or stop or len(ids)==192
            group.append(dict(index=j,arm=arm,u=x['u'],q=x['q'],n_in=len(t['prompt']),
                n_out=len(ids),prefix=len(pre),end=stop,empty=not t['content'].strip(),
                only_prefix=bool(pre and not tok.decode(t['generated'],skip_special_tokens=True).strip()),
                content_hash=hashlib.sha256(t['content'].encode()).hexdigest()))
        denoms[arm]=dict(n=len(group),empty=sum(a['empty'] for a in group),cut=sum(not a['end'] for a in group),
                  prefix_only=sum(a['only_prefix'] for a in group),max_in=max(a['n_in'] for a in group))
        summaries.extend(group)
    assert all(a['n_in']==b['n_in'] for a,b in zip(summaries[140:280],summaries[280:],strict=True))
    dump(out/'samples.jsonl',summaries)
    ok=dict(folder=folder,check=check,n=420,generated=280,carried=140,arm=denoms,diag=z['diag'],api=0,updates=0,
        verified=z['sha'],matched=140,replay=8,gate=gate['lock'],passed=True,tokenizer=sha(TOKENIZER),adapter=cfg['adapter'])
    write(out/'verified.json',ok);print(denoms,z['diag'])
