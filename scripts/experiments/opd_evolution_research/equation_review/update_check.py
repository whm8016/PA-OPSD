"""Independent CPU readback of frozen logits, example-normalised gradients and actual adapter deltas."""
from .common import *
from . import training
from .ship import verify
from .check import measure, EOS
from tokenizers import Tokenizer
from safetensors.numpy import load_file
import numpy as np
import statistics,math

def digest_state(f):
    x=load_file(str(f))
    assert len(x)==392
    h=hashlib.sha256()
    for k,v in sorted(x.items()):
        assert np.isfinite(v).all() and v.dtype==np.float32
        assert '.lora_A.weight' in k or '.lora_B.weight' in k
        h.update(k.encode());h.update(v.tobytes())
    return h.hexdigest(),x

def changed(a,b,meta):
    assert a.keys()==b.keys()
    changed=sum(not np.array_equal(a[k],b[k]) for k in a)
    sq=sum(float(np.square(a[k].astype(np.float64)-b[k]).sum()) for k in b)
    assert meta['changed']==changed>0 and np.isclose(math.sqrt(sq),meta['L2'],rtol=1e-5)
    # Recompute the effective product delta via Gram matrices, summing cross terms separately.
    total=0;count=0
    def inner(x,y,k):
        z=k.replace('lora_A','lora_B')
        m=x[z].astype('float64').T@y[z]
        n=x[k].astype('float64')@y[k].T
        return float((m*n).sum())
    for k in a:
        if 'lora_A.' not in k:continue
        s=4*(inner(a,a,k)+inner(b,b,k)-2*inner(a,b,k))
        assert s>=-1e-8
        total+=max(s,0)
        count+=s>1e-14
    assert count==meta['products']>0 and np.isclose(math.sqrt(total),meta['product_L2'],rtol=1.e-5)

def head(t,v='P'):
    x=t['draft']
    return t['head'][v]+x+([] if x[-1]==EOS else [EOS])+t['suffix']

def validate_loss(row,key,targets,weight,trace):
    x=row[key];n=len(targets)
    lens=[len(t) for t in targets]
    assert x['count']==lens and x['n']==sum(lens) and x['masked']==max(lens)*n-sum(lens)
    assert x['scale']==weight and x['error']<2.e-6 and x['norm']>0
    assert math.isclose(x['loss'],statistics.mean(x['row_losses']),abs_tol=2.e-5)
    assert x['weighted']==x['loss']*weight and x['exact_eos']==[t[-1] for t in targets]
    assert row[key+'_grad']['norm']>0 and row[key+'_grad']['nonzero']>0
    if trace:
        for i,t in enumerate(targets):
            pad=max(lens)-len(t)
            assert x['labels'][i]==[0]*pad+t
            assert x['mask'][i]==[False]*pad+[True]*len(t)
            assert not any(x['position_norm'][i][:pad]) and not any(x['action_grad'][i][:pad])
            assert math.isclose(x['row_losses'][i],statistics.mean(x['per'][i][pad:]),abs_tol=2.e-5)
            for j in range(pad,max(lens)):
                exact=(x['p'][i][j]-x['target'][i][j])*weight/(n*len(t))
                assert abs(exact-x['action_grad'][i][j])<=2.e-6
                if key=='ce':assert x['target'][i][j]==1
    return x['n']

def divergence(fixed,live):
    dif=0;contexts=0;total=0;seqs=0
    for x,y in zip(fixed,live,strict=True):
        assert x['seed']==y['seed'] and x['i']==y['i']
        for a,b in zip(x['rollout'],y['rollout'],strict=True):
            seqs+=1
            dif+=int(a!=b)
            for j in range(max(len(a),len(b))):
                total+=1
                contexts+=int(j>=min(len(a),len(b)) or a[:j]!=b[:j])
    return dict(different=dif,seqs=seqs,changed_prefix_or_length=contexts,union_positions=total)

def run(out,folder,ok=''):
    p,r,s,d=verify(folder)
    short=s['mode']=='update_smoke'
    if s.get('evolution'):
        from .evolve import plan
        cfg,tasks,*_=plan(s['start'],s['experience'],s['mode'])
    else:
        cfg,tasks=training.plan(s['trial'],s['mode'])
        if not short:
            assert {k:sha(v) for k,v in training.reviewed(ok).items()}==s['src']
    assert all(s[k]==v for k,v in cfg.items())
    assert rows(p/'tasks.jsonl')==tasks
    assert s['n']==len(tasks) and s['parent']==cfg['parent'] and d['frozen']
    info=read(r/'config.json')
    assert len(info['trainable'])==392 and info['eos']==EOS and info['vocabulary']>EOS
    assert info['entry']=='v3.py equation-review' and info['trial']==s['trial']
    assert all('.lora_' in k and '.default.' in k for k in info['trainable'])
    # Changing the sequence length also changes BF16 kernels. Preserve that diagnostic,
    # and require bit equality on the much stronger fixed-shape intervention below.
    assert all(math.isfinite(q['error']) and q['seq']==len(head(tasks[0],aud['view']))-1+q['j'] and
        q['token']==tasks[0]['gold'][q['j']] for aud in d['shifts'] for q in aud['shift'])
    init=None
    if short or s['parent'] is not None:
        a0,init=digest_state(r/'init.safetensors' if short else p/'parent.safetensors')
        assert a0==d['init'] and (s['parent'] is None or s['parent']==a0)
    tok=Tokenizer.from_file(str(TOK))
    records=rows(r/'updates.jsonl')
    refs={t['q']:t for t in rows(use('roles02','samples.jsonl'))}
    gen=rows(r/'samples.jsonl')
    summary={}
    logs={}
    before=[]
    for arm,teacher in cfg['arms'].items():
        state=d['arms'][arm]
        before.append(state['before'])
        file=r/(arm+'.safetensors')
        assert state['file']==sha(file)
        a1,weights=digest_state(file)
        assert a1==state['hash']!=d['init']
        assert sum(v.size for v in weights.values())==info['parameters']
        if init is not None:changed(init,weights,state['delta'])
        assert state['reloaded'] and state['frozen'] and state['delta']['products']>0
        assert state['before']['teacher']==state['after']['teacher']
        assert state['before']['student']!=state['after']['student']
        log=logs[arm]=[t for t in records if t['arm']==arm]
        assert len(log)==state['steps']==(len(tasks)+3)//4
        w=1 if arm=='ce' else cfg['ce']
        ce=kl=0
        for j,t in enumerate(log):
            g=tasks[4*j:4*j+4]
            assert t['teacher']==teacher and t['step']==j+1 and t['lr']==s['lr']
            assert t['i']==[x['i'] for x in g] and t['public']==[head(x) for x in g]
            assert t['grad']['norm']>0 and t['grad']['nonzero']>0
            if j==0:
                assert t['after']!=d['init']
                for role in (['ce'] if w==1 else ['ce','kl','teacher']):
                    y=g[0]['gold'] if role=='ce' else t['rollout'][0]
                    check=t['causal_'+role]
                    assert [a['j'] for a in check]==sorted({0,len(y)//2,len(y)-1})
                    assert all(a['token']==y[a['j']] and a['visible']>0 and a['future']==0
                         and a['position']==a['width']-len(y)+a['j'] for a in check)
            if short and j==1:assert t['active_difference']>0
            ce+=validate_loss(t,'ce',[x['gold'] for x in g],w,short)
            if arm=='ce':
                assert 'kl' not in t and not t['privileged'] and 'rollout' not in t
                continue
            assert t['privileged']==[head(x,teacher) for x in g]
            for x,a,b in zip(g,t['rollout'],t['text'],strict=True):
                assert 1<=len(a)<=36 and EOS not in a[:-1] and (a[-1]==EOS or len(a)==36)
                assert tok.decode(a,skip_special_tokens=True)==b
            assert t['seed']==s['trial']*10000+j+1
            kl+=validate_loss(t,'kl',t['rollout'],1-w,short)
        if short:assert log[-1]['after']==a1
        summary[arm]=dict(ce=ce,kl=kl,steps=len(log),first=log[0]['after'],final=a1,**state['delta'],
            divergence=statistics.mean(x['kl']['loss'] for x in log) if kl else None,
            cosine=statistics.mean(x['cosine'] for x in log if 'cosine' in x) if any('cosine' in x for x in log) else None,
            minimum_grad=min(t['grad']['norm'] for t in log),seconds=state['seconds'])
    assert all(x==before[0] for x in before)
    assert len(records)==sum(map(len,logs.values()))
    diff=None
    if 'fixed' in logs:
        def omit(a):
            return {k:v for k,v in a.items() if k not in ['arm','seconds','peak']}
        assert omit(logs['fixed'][0])==omit(logs['live'][0])
        diff=divergence(logs['fixed'],logs['live'])
    if not short and s['trial']==42:
        prev=read(use(ok,'verified.json'))
        assert prev['init']==d['init'] and prev['anchor']==before[0]
        for k in summary:assert summary[k]['first']==prev['arms'][k]['first']
    assert len(gen)==len(cfg['arms'])*cfg['show']
    scored=[]
    for arm in cfg['arms']:
        for t,z in zip(tasks[:s['show']],[g for g in gen if g['arm']==arm],strict=True):
            assert z['head']==head(t) and z['i']==t['i'] and z['q']==t['q']
            v=refs[t['q']]
            scored.append(dict(arm=arm,i=t['i'],q=t['q'],truth=v['base'],ref=v['reference'],
                draft=tok.decode(t['draft'],skip_special_tokens=True),**measure(z,tok,v['base'])))
    lines(out/'samples.jsonl',scored)
    rec=dict(mode=s['mode'],passed=True,n=len(tasks),trial=s['trial'],arms=summary,diff=diff,
            src=s['src'],training=s['training'],folder=folder,peak=d['peak'],anchor=before[0],init=d['init'],
            shifts=max(q['error'] for aud in d['shifts'] for q in aud['shift']),
            grad=max(t[k]['error'] for t in records for k in ['ce','kl'] if k in t),
            params=info['parameters'],generation=len(gen),api=0)
    write(out/'verified.json',rec)
    print({k:(v['steps'],v['ce'],v['kl'],v['products'],v['product_L2']) for k,v in summary.items()})
    print(diff,rec['grad'],rec['peak'],len(gen))
