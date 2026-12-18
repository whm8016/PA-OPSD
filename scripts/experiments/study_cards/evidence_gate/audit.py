"""Verify the two serialized adapters, direct gradients and exactly one free reply per learner."""
import numpy as np,math
from safetensors.numpy import load_file
from .panel import *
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
    assert len(steps)==u['step']==math.ceil(len(data)/4) and len(pos)==4*len(data)
    for i,row in enumerate(steps):
        people=data[i*4:i*4+4];p=pos[i*16:i*16+16]
        assert row['people']==len(people) and row['n']==sum(t['n'] for t in p)
        assert row['lr']==1e-5 and row['step']==i+1 and row['grad']>0 and row['delta']>0
        assert math.isclose(row['loss'],sum(t['ce']*t['coef'] for t in p))
        for j,t in enumerate(p):
            x=people[j//4]
            which=j%2 if name=='plain' else j%4
            v=choose(x,name)[j%4]
            assert v['prompt']==x['options'][which]['prompt'] and t['present']==bool(split(v)[1][H])
            assert (t['step'],t['side'],t['id'],t['which'])==(i+1,j%4,x['id'],which)
            assert v['tokens']==t['target'] and t['n']==len(t['target'])-3 and t['start']==3
            assert t['grad'][:3]==[0]*3 and min(t['grad'][3:])>0 and t['err']<2e-6
            assert t['coef']==.25/len(people) and (t['shift']<2.5 if smoke else t['shift'] is None)
    mode='_pilot' if smoke else '_mix'
    mix=read(o/(name+mode+'.jsonl'))
    assert len(mix)==4*len(dev) and read(o/(name+'_pilot.jsonl'))==mix[:16]
    controls=0
    for j in range(0,len(mix),4):
        for l in [j,j+1]:
            if mix[l]['prompt']==mix[l+2]['prompt']:
                controls+=1
                assert mix[l]==mix[l+2]
    assert controls==(0 if smoke else 8)
    for key in VIEWS+['dev']:
        src=read(BASE/'panel01'/(key+'.jsonl'))
        if smoke:src=src[:4]
        records=read(o/(name+'_'+key+'.jsonl')) if key=='dev' else mix[VIEWS.index(key)::4]
        for x,r in zip(src,records,strict=True):
            assert r['prompt']==x['prompt']==prompt(tok,x['public']) and r['id']==x['id'] and r['prediction']==x['prediction']
            assert len(r['tokens'])<=16 and tok.decode(r['tokens'])==r['content']
            assert all(r[k]==v for k,v in status(x,r['content']).items())
    assert len(read(o/(name+'_batch.jsonl')))==8
    assert read(o/(name+'_reload.jsonl'))==read(o/(name+'_batch.jsonl'))
    return dict(delta=delta,max_err=max(t['err'] for t in pos),max_shift=max(t['shift'] for t in pos) if smoke else None,
        steps=len(steps),grad=[s['grad'] for s in steps],n=sum(s['n'] for s in steps),min_first=min(t['grad'][t['start']] for t in pos),
        complete=sum(bool(t['content']) for t in records),hit=sum(t['hit'] for t in records),cap=sum(len(t['tokens'])==16 for t in records),
        weight=u['sha'],snapshot=u['snapshot'],effective=u['effective'])
def run(out,stage):
    out.mkdir()
    p=BASE/'panel01';o=BASE/stage/'result';smoke=stage.startswith('smoke')
    receipt=load(o.parent/'returned.json')
    assert receipt['rc']=='0' and receipt['sha']==sha(o.parent/'return.tar')
    code=sha(Path(__file__).with_name('learn.py'));panel=sha(p/'manifest.json')
    for k,v in load(p/'manifest.json')['files'].items():assert sha(p/k)==v
    complete=verify(o);cfg=load(o/'config.json')
    assert cfg['joint_batch']==8 and cfg['prefix']==3 and complete['api']==0
    assert load(p/'manifest.json')['code']==sha(Path(__file__).with_name('panel.py'))
    assert complete['entry']==code and cfg['input']==complete['inputs']==panel and cfg['plan']==sha(BASE/'预案.md')
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28' and cfg['seed']==1216 and cfg['dev']==16
    assert cfg['code'][0]==sha(o.parent/'engine.py') and cfg['generation_batch']==4
    parent=OLD/'uniform/adapter/adapter_model.safetensors'
    assert sha(parent)==cfg['parent'] and cfg['lr']==1e-5
    train,dev=[read(p/(x+'.jsonl')) for x in ('train','dev')]
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    if smoke:
        train,dev=train[:4],dev[:4]
        for x,r in zip(dev,read(o/'parent.jsonl'),strict=True):
            assert r['prompt']==x['prompt'] and r['id']==x['id'] and r['prediction']==x['prediction']
    res={k:verify_arm(o,k,train,dev,smoke,parent,tok) for k in ['plain','paired']}
    assert res['plain']['weight']!=res['paired']['weight'] and res['plain']['n']==res['paired']['n']
    a,b=[read(o/(k+'_positions.jsonl')) for k in ['plain','paired']]
    for x,y in zip(a,b,strict=True):
        assert x['id']==y['id'] and x['target']==y['target'] and x['coef']==y['coef']
        if x['step']==1 and x['side']<2:assert x==y
    assert all(t['present'] for t in a) and sum(not t['present'] for t in b)==len(b)//2
    assert read(o/'batch_parent.jsonl')!=read(o/'paired_batch.jsonl')
    if not smoke:
        assert res['paired']['n']==load(p/'manifest.json')['total']
        prev=BASE/load(BASE/'audit_smoke01/verified.json')['stage']/'result'
        refcfg=load(prev/'config.json')
        assert all(refcfg[k]==v for k,v in cfg.items() if k!='stage')
        assert verify(prev)['entry']==code
        comparisons={}
        for arm in res:
            before,after=[read(f/(arm+'_steps.jsonl'))[0] for f in (prev,o)]
            assert all(before[k]==after[k] for k in ('lr','step','loss','people','n'))
            small,large=[read(f/(arm+'_positions.jsonl'))[:16] for f in (prev,o)]
            assert len(small)==len(large)==16
            for s,t in zip(small,large,strict=True):
                assert all(s[k]==t[k] for k in ('step','id','side','start','n','coef','ce','grad','err'))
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
