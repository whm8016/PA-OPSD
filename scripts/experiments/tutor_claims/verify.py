"""Independently verify packet, all cells, direct gradients and actual LoRA receipts."""
from pathlib import Path
import math,sys,tarfile,hashlib
from ..tutor_repair import task as t
from .precheck import tokenizer,ids
from .blocks import group_examples,pick
from collections import Counter

def close(a,b,atol=1e-5):
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=atol,(a,b)
def margins(nll,truth):
    return [(b-a)*x for (a,b),x in zip(nll,truth,strict=True)]

def check_probe(p,items,phrase,rev,tok):
    recs=t.rows(p)
    for record,item in zip(recs,items,strict=True):
        x=group_examples(item,phrase,rev,t,tok,ids)
        assert record['key']==item['key'] and record['cur']==x[0]['cur']
        assert record['phrase']==phrase and record['rev']==rev
        assert record['prefixes']==[b['prefix'] for b in x[:4:2]]
        assert record['prompt']==[b['prompt'] for b in x[::4]]
        assert record['signs']==[b['sign'] for b in x[::2]]
        assert record['suffix']==[b['target'] for b in x[:2]] and all(record['canonical'])
        m=margins(record['nll'],record['signs'])
        for a,b in zip(m,record['cell'],strict=True):close(a,b)
        close(sum(m)/4,record['m'])
        assert record['hits']==sum(a>0 for a in m)
    return recs

def check_step(p,tag,items,weight,tok,parent,weights=None,posthoc=None):
    rec=t.read(p/(tag+'_receipt.json')) if posthoc is None else posthoc
    assert rec['parent']==parent and rec['sha']==t.digest((weights or p)/tag/'adapter_model.safetensors')
    assert rec['sha']!=parent and rec['updated']==196
    if posthoc is None:
        assert rec['reference_equal'] and rec['reloaded'] and rec['logits']>0
    else:
        assert tag=='random3' and rec['interrupted'] and not (p/(tag+'_receipt.json')).exists()
    assert min(rec['l2'],rec['min_norm'])>0
    xs=t.rows(p/(tag+'_examples.jsonl'))
    steps=t.rows(p/(tag+'_updates.jsonl'))
    assert len(steps)==len(items)==rec['steps']
    for i,(x,r,b) in enumerate(zip(xs,steps,items,strict=True)):
        assert r['step']==i+1 and r['key']==b['key'] and r['grad']>0
        assert r['lr']==2e-5 and r['weight']==weight
        if i==0:assert len(r['single_delta'])==4 and max(r['single_delta'])<2.5
        assert x==group_examples(b,'fit',False,t,tok,ids)
        signs=[g['sign'] for g in x[::2]]
        means=[]
        grads=[]
        h=1/(1+math.exp(r['m']-.5))
        for j,g in enumerate(x):
            n=len(g['target'])
            target=r['target'][j]
            gap=len(target)-n
            assert gap>=0 and target==[-100]*gap+g['target']
            assert r['CE'][j][:gap]==[0.]*gap and r['audit']['grad_norms'][j][:gap]==[0.]*gap
            means.append(sum(r['CE'][j])/n)
            sign=g['sign']*(1-2*g['choice'])
            coef=((1 if sign==1 else 0)+sign*h*weight)/(4*n)
            close(coef,r['audit']['coeff'][j],1e-6)
            grads.extend((math.exp(-v)-1)*coef for v in r['CE'][j][gap:])
        true=sum(means[2*j+int(s<0)] for j,s in enumerate(signs))/4
        m=sum(margins(list(zip(means[::2],means[1::2])),signs))/4
        close(r['m'],m)
        close(r['loss'],true+weight*math.log1p(math.exp(.5-m)))
        for s,tgt in zip(grads,r['audit']['target_grad'],strict=True):close(s,tgt,1e-6)
        assert len(grads)==r['all_tokens']
        assert r['supervised']==sum(len(g['target']) for g in x if g['choice']==int(g['sign']<0))
    assert rec['all_tokens']==sum(x['all_tokens'] for x in steps)
    assert rec['supervised']==sum(x['supervised'] for x in steps)
    return rec

def joint(one,two):
    ok=[int(x['hits']==4 and y['hits']==4) for x,y in zip(one,two,strict=True)]
    return dict(n=len(ok),passed=sum(ok),right=sum(r['hits'] for r in one+two),cells=8*len(ok))

def recover_random(p,weights,parent):
    import torch
    from safetensors.torch import load_file
    assert parent==t.digest(weights/'random2/adapter_model.safetensors')
    path=weights/'random3/adapter_model.safetensors'
    assert t.digest(path)=='af9ebeed890980f6dee15b9c33c9f1635819b0e8e06b5c216602baa1ac76030d'
    state=load_file(str(path))
    old=load_file(str(weights/'random2/adapter_model.safetensors'))
    assert len(state)==392 and state.keys()==old.keys()
    cfg=t.read(p/'random3/adapter_config.json')
    assert cfg==t.read(p/'random2/adapter_config.json') and cfg['lora_alpha']==2*cfg['r']
    norms=[]
    for name in state:
        if not name.endswith('lora_A.weight'):continue
        key=name.replace('lora_A.weight','lora_B.weight')
        a=torch.cat([state[name],old[name]],0).double()
        b=torch.cat([state[key],-old[key]],1).double()
        v=4*((b.T@b)*(a@a.T)).sum().item()
        assert v>0 and math.isfinite(v)
        norms.append(v)
    s=t.rows(p/'random3_updates.jsonl')
    assert len(s)==8 and len(norms)==196
    return dict(interrupted=True,tag='random3',parent=parent,sha=t.digest(path),steps=len(s),
                all_tokens=sum(x['all_tokens'] for x in s),supervised=sum(x['supervised'] for x in s),
                min_norm=min(x['grad'] for x in s),l2=math.sqrt(sum(norms)),updated=len(norms),
                reference_equal=None,reloaded=None,logits=None)

def run(o,stage):
    import re
    mode=re.sub('[0-9]+','',stage)
    base=o/stage
    recovery=(base/'interrupted.json').exists()
    weights=None
    if recovery:
        assert stage=='fit01' and not (base/'exitcode').exists()
        info=t.read(base/'interrupted.json')
        assert t.digest(base/'run.log')==info['log'] and 'Terminated' in (base/'run.log').read_text('utf8')
        assert t.digest(Path(info['archive']))==info['sha']
        weights=Path(info['weights'])
        with tarfile.open(info['archive']) as arc:
            for entry in arc:
                if not entry.isfile():continue
                src=weights.parent if entry.name.endswith('.safetensors') else base
                assert t.digest(src/entry.name)==hashlib.sha256(arc.extractfile(entry).read()).hexdigest()
    else:assert (base/'exitcode').read_text().strip()=='0'
    assert t.digest(o/(stage+'.tgz'))==t.read(o/(stage+'.launch.json'))['packet']
    p=base/'result'
    cfg=t.read(p/'config.json')
    conf=t.read(p/'run.json')
    with tarfile.open(o/(stage+'.tgz')) as packet:
        for k,h in conf['code'].items():
            assert hashlib.sha256(packet.extractfile(k).read()).hexdigest()==h
    panel=o/'cross01'
    assert cfg['input']==t.digest(panel/'manifest.json') and cfg['plan']==t.digest(o/'训练预注册.md')
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert cfg['parent']=='d4af9ecd9dc0febf5244995511b476e507efcb4f88eeefb5ed496cca722ac2f0'
    assert cfg['stage']==stage and cfg['seed']==conf['seed']==1216
    assert cfg['code']==[conf['code']['engine.py'],conf['code']['task.py']]
    assert conf['batch']==8 and conf['gradient_accumulation']==1 and conf['lr']==2e-5
    result=t.read(p/'done.json') if not recovery else t.rows(p/'history.jsonl')
    tok=tokenizer()
    get=lambda name:t.rows(panel/(name+'.jsonl'))
    chk=lambda name,bs,form='fit',rev=False:check_probe(p/(name+'.jsonl'),bs,form,rev,tok)
    audit=dict(ok=True,eligible_to_continue=True,api=0,code=conf['code'],plan=cfg['plan'],archive=info['sha'] if recovery else t.digest(o/(stage+'.tar')))
    if recovery:audit.update(interrupted=True,eligible_for='zero-update inference only',missing=['random3 reload receipt','done.json','exitcode'])
    def free(tag,pub):
        rs=t.rows(p/(tag+'.jsonl'))
        for v,b in zip(rs,pub,strict=True):
            assert v['id']==b['id'] and v['prediction']==b['prediction']
            assert v['prompt']==ids(tok,b['public']) and len(v['tokens'])<=192
            assert v['content']==tok.decode(v['tokens'],skip_special_tokens=True)
            assert all(v[k]==z for k,z in t.status(b,v['content']).items())
        return dict(n=len(rs),empty=sum(not x['content'] for x in rs),cap=sum(len(x['tokens'])==192 for x in rs))
    if mode=='confirm':
        assert result['steps']==0
        bs=get('admit')
        a,b=[chk('confirm'+str(j),bs,'held',bool(j)) for j in (0,1)]
        audit['held']=joint(a,b)
        audit['fit']=sum(x['hits']==4 for x in chk('trainform',bs))
        audit['eligible_to_continue']=audit['held']['passed']/len(bs)<.95
    elif mode=='smoke':
        assert result['steps']==2
        bs=get('smoke')
        pre=chk('zero',bs)
        chk('held',bs,'held')
        one=[next(x for x in bs if x['key']==pick(pre,1216,1)[0]['key'])]
        cases=[x for b in bs[:2] for x in b['cases']]
        audit['before']=free('before',cases)
        for name,w in [('ce',0),('live',1)]:
            audit[name]=check_step(p,name,one,w,tok,cfg['parent'])
            chk(name+'_after',one)
            audit[name+'_free']=free(name+'_free',cases)
        audit['eligible_to_continue']=all(audit[k]['empty']==0 for k in ('before','ce_free','live_free'))
    elif mode=='fit':
        assert t.rows(p/'history.jsonl')==result and len(result)==(11 if recovery else 12)
        hashes={a:cfg['parent'] for a in ['live','fixed','ce','random']}
        receipts=[]
        for k in range(1,4):
            bs=get('r'+str(k))
            ix={x['key']:x for x in bs}
            base_scores=chk('initial'+str(k),bs)
            actual=base_scores if k==1 else chk('current'+str(k),bs)
            for j,arm in enumerate(hashes):
                selected=pick(actual if arm=='live' else base_scores,1216+k,8,arm=='random')
                posthoc=None
                if recovery and k==3 and arm=='random':
                    posthoc=recover_random(p,weights,hashes[arm])
                    row=dict(k=k,arm=arm,items=[x['key'] for x in t.rows(p/'random3_updates.jsonl')],
                             parent=posthoc['parent'],sha=posthoc['sha'],actual='random3')
                    audit['reconstructed_last_selection']=row
                else:row=result[(k-1)*4+j]
                assert row['items']==[x['key'] for x in selected] and row['arm']==arm
                assert row['k']==k and row['parent']==hashes[arm]
                tag='live1' if arm=='fixed' and k==1 else arm+str(k)
                r=check_step(p,tag,[ix[x['key']] for x in selected],int(arm!='ce'),tok,hashes[arm],weights,posthoc)
                assert r['sha']==row['sha'] and row['actual']==tag
                hashes[arm]=r['sha']
                if not (arm=='fixed' and k==1):receipts.append(r)
        assert sum(r['steps'] for r in receipts)==88
        audit.update(receipts=receipts,models=hashes)
    else:
        hashes=t.read(o/'fit01/verified.json')['models']
        for arm,h in dict(start=cfg['parent'],**hashes).items():
            assert t.read(p/(arm+'_model.json'))['sha']==h
            bs=get(mode)
            if mode=='original':audit[arm]=free(arm+'_A',bs)
            else:audit[arm]=joint(*[chk(arm+str(j),bs,'held',bool(j)) for j in (0,1)])
    if stage in ('confirm02','gate01','dev01','original01'):
        assert conf['recovery']==t.digest(o/'adapter_hashes.json')
        assert t.read(o/'adapter_hashes.json')==dict(start=cfg['parent'],**t.read(o/'fit01/verified.json')['models'])
        assert result['api']==result['steps']==0
    if stage in ('confirm02','gate01','dev01'):
        assert conf['aligned'] and conf['updates']==result['steps']==result['api']==0
        arms=['confirm'] if mode=='confirm' else ['start','live','fixed','ce','random']
        records=[x for name in arms for rev in [0,1] for x in t.rows(p/(name+str(rev)+'.jsonl'))]
        ce=t.rows(p/'equal.jsonl')
        for x,y in zip(records,ce,strict=True):
            assert x['key']==y['key'] and len(y['ce'])==8
            gap=max(abs(y['ce'][j][0]-y['ce'][j+1][0]) for j in range(0,8,2))
            assert gap==y['gap'] and gap<1e-5
            for j,line in enumerate(y['ce']):
                assert len(line)==len(x['suffix'][j%2])
                close(sum(line)/len(line),x['nll'][j//2][j%2])
        audit['common_token']=dict(n=4*len(ce),max_gap=max(y['gap'] for y in ce))
    t.write(base/'verified.json',audit)
    print(str(audit)[-600:])
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
