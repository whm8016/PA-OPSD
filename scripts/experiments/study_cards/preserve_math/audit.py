"""Verify the two serialized adapters, direct gradients and exactly one free reply per learner."""
import numpy as np,math
from safetensors.numpy import load_file
from ..time_binding.pack import *
from .panel import BASE,SOURCE
from .diagnose import run as diagnose
from ..math_weight.pack import verify
from ...tutor_repair.task import status
from ..lesson_rank.pack import OLD

def verify_arm(o,name,data,dev,smoke,parent,tok):
    u=load(o/(name+'_update.json'));f=o/name/'adapter_model.safetensors'
    assert sha(f)==u['sha'] and u['snapshot']==sha(parent)
    a,b=load_file(parent),load_file(f)
    assert a.keys()==b.keys() and len(a)==u['tensors']==392
    d=[float(np.square(a[k].astype(float)-b[k]).sum()) for k in a]
    delta=math.sqrt(sum(d))
    assert min(d)>0 and math.isclose(delta,u['delta'],rel_tol=1e-4)
    steps=read(o/(name+'_steps.jsonl'));pos=read(o/(name+'_positions.jsonl'))
    assert len(steps)==u['step']==len(data)//8 and len(pos)==len(data)
    for i,row in enumerate(steps):
        people=data[i*8:i*8+8];p=pos[i*8:i*8+8]
        assert 0<row['clipped']<=1.00001 and len(p)==8
        assert row['people']==len(people) and row['n']==sum(len(t['target']) for t in p)
        assert row['lr']==1e-5 and row['step']==i+1 and row['grad']>0 and row['delta']>0
        assert math.isclose(row['loss'],sum(t['loss'] for t in p))
        for x,t in zip(people,p,strict=True):
            assert (x['id'],x['tokens'],x['task'],x.get('bad'))==(t['id'],t['target'],t['task'],t['bad'])
            assert t['start']==len(x['prompt'])+len(x['context'])-1
            assert t['step']==i+1 and t['err']<2e-6 and len(t['grad'])==len(x['tokens'])
            assert t['positive']<=0 and (t['shift']<2.5 if smoke else t['shift'] is None)
            if x['task']=='repair':
                assert t['positive']<=0<=t['negative'] and max(t['grad'])>0
            elif name=='repair':
                assert t['loss']==0 and max(t['grad'])==0
            else:
                assert t['loss']>0 and max(t['grad'])>0
    records=read(o/(name+'_dev.jsonl'))
    for x,r in zip(dev,records,strict=True):
        assert r['prompt']==x['prompt']==prompt(tok,x['public']) and r['id']==x['id'] and r['prediction']==x['prediction']
        assert len(r['tokens'])<=192 and tok.decode(r['tokens'])==r['content']
        assert all(r[k]==v for k,v in status(x,r['content']).items())
    assert read(o/(name+'_reload.jsonl'))==read(o/(name+'_batch.jsonl'))
    return dict(delta=delta,max_err=max(t['err'] for t in pos),max_shift=max(t['shift'] for t in pos) if smoke else None,
        steps=len(steps),grad=[s['grad'] for s in steps],n=sum(s['n'] for s in steps),nonzero=sum(g>0 for t in pos for g in t['grad']),
        direction=sum(t['positive']<0<t['negative'] for t in pos if t['task']=='repair'),
        retained=sum(max(t['grad'])>0 for t in pos if t['task']=='keep'),
        complete=sum(bool(t['content']) for t in records),hit=sum(t['hit'] for t in records),cap=sum(len(t['tokens'])==192 for t in records),
        weight=u['sha'],snapshot=u['snapshot'],effective=u['effective'])
def run(out,stage):
    out.mkdir()
    p=BASE/'panel01';o=BASE/stage/'result';smoke=stage.startswith('smoke')
    receipt=load(o.parent/'returned.json')
    assert receipt['rc']=='0' and receipt['sha']==sha(o.parent/'return.tar')
    code=sha(Path(__file__).with_name('learn.py'));panel=sha(p/'manifest.json')
    for k,v in load(p/'manifest.json')['files'].items():assert sha(p/k)==v
    complete=verify(o);cfg=load(o/'config.json')
    assert cfg['views']==1 and cfg['prefix']==0 and complete['api']==0
    assert load(p/'manifest.json')['code']==sha(Path(__file__).with_name('panel.py'))
    assert complete['entry']==code and cfg['input']==complete['inputs']==panel and cfg['plan']==sha(BASE/'预案.md')
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28' and cfg['seed']==1216 and cfg['dev']==(16 if smoke else 140)
    assert cfg['code'][0]==sha(o.parent/'engine.py') and cfg['generation_batch']==16
    parent=OLD/'uniform/adapter/adapter_model.safetensors'
    assert sha(parent)==cfg['parent'] and cfg['lr']==1e-5
    r,k,dev=[read(p/(x+'.jsonl')) for x in ('repair','keep','dev')]
    train=[x for i in range(0,16,4) for x in r[i:i+4]+k[i:i+4]]
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    if smoke:
        train,dev=train[:8],dev[:16]
        ref=read(SOURCE/'fit01/result/u16.jsonl')
        for x,r,v in zip(dev,read(o/'parent.jsonl'),ref[:16],strict=True):
            assert r['tokens']==v['tokens'] and r['content']==v['content']
            assert r['prompt']==x['prompt'] and r['id']==x['id'] and r['prediction']==x['prediction']
    res={k:verify_arm(o,k,train,dev,smoke,parent,tok) for k in ['repair','preserve']}
    assert res['repair']['weight']!=res['preserve']['weight'] and res['repair']['n']==res['preserve']['n']
    assert res['preserve']['n']==sum(len(x['tokens']) for x in train)
    assert all(x['direction']>0 for x in res.values())
    assert res['repair']['retained']==0 and res['preserve']['retained']==len(train)//2
    u,v=[read(o/(name+'_positions.jsonl')) for name in ('repair','preserve')]
    assert u[:4]==v[:4]
    if not smoke:
        for tag in ['parent','repair','preserve']:
            for x,y in zip(r+k,read(o/(tag+'_free.jsonl')),strict=True):
                assert y['id']==x['id'] and y['prompt']==x['prompt']==prompt(tok,x['public'])
                assert tok.decode(y['tokens'])==y['content'] and len(y['tokens'])<=192
                assert all(y[f]==a for f,a in status(x,y['content']).items())
    diagnose(out/'diagnose',stage)
    if not smoke:
        prev=BASE/load(BASE/'audit_smoke01/verified.json')['stage']/'result'
        refcfg=load(prev/'config.json')
        assert all(refcfg[k]==v for k,v in cfg.items() if k not in ('stage','dev'))
        assert verify(prev)['entry']==code
        comparisons={}
        for arm in res:
            before,after=[read(f/(arm+'_steps.jsonl'))[0] for f in (prev,o)]
            assert all(before[k]==after[k] for k in ('lr','step','loss','people','n'))
            small,large=[read(f/(arm+'_positions.jsonl'))[:8] for f in (prev,o)]
            assert len(small)==len(large)==8
            for s,t in zip(small,large,strict=True):
                assert all(s[k]==t[k] for k in ('step','id','target','task','bad','loss','grad','err'))
            comparisons[arm]=dict(short=before,formal=after,identical_direct_tokens=after['n'],
                gradient_relative=after['grad']/before['grad']-1,delta_relative=after['delta']/before['delta']-1)
        save(out/'first_step.json',comparisons)
        # Require exact direct supervision. Flag large downstream drift separately.
        for c in comparisons.values():
            assert max(abs(c['gradient_relative']),abs(c['delta_relative']))<0.001
    print(res)
    save(out/'verified.json',dict(ok=True,stage=stage,api=0,result=res,panel=panel,code=code,entry=sha(Path(__file__)),done=sha(o/'done.json')))
if __name__=='__main__':
    assert __debug__
    run(BASE/sys.argv[1],sys.argv[2])
