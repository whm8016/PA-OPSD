"""Check actual per-token gradients, IDs, branch counts and public deployment."""
import math
from . import *
from ..tutor_harness20.design import encode,tokenizer
from ..opd_evolution_research.content_deck import ARCH,REFERENCE
from ..opd_evolution_research.endpoint import measure

def verify(job,b,samples,*,recovered=None):
    v=job/'result'
    if recovered is None:
        done=read(v/'done.json')
    else:
        assert not (v/'done.json').exists() and b['key']=='local' and not b['smoke']
        assert recovered['updates']==0 and recovered['adapter']==sha(v/'adapter/adapter_model.safetensors')
        assert recovered['teacher']==BASE and recovered['rows']==68 and recovered['replay']==12
        done=recovered
    steps=rows(v/'steps.jsonl')
    assert done['seed']==42 and done['params']==392 and len(done['norms'])==196
    assert all(math.isfinite(x['frobenius']) and x['frobenius']>0 for x in done['norms'].values())
    assert len(steps)==done['steps']==len(samples)//4
    t=tokenizer()
    records=rows(v/'rollouts.jsonl')
    keys=('demo','fix','kl')
    actual=dict.fromkeys(keys,0)
    counted=dict.fromkeys(keys,0)
    err=0
    for x,r in zip(samples,records,strict=True):
        assert r['id']==x['id'] and x['i']==r['i'] and x['active']==r['active']
        assert r['prompt']==encode(x['public']) and r['tokens']==x['demo']
        exp={'demo':(len(x['demo']),.25,0)}
        if x['active']:
            k=x['k']
            h=0 if k==3 and r['live'][:3]!=x['fix'][:3] else k
            assert r['h']==h and r['k']==k and t.decode(x['fix'][k:])==x['step']
            n=min(len(x['fix'])-k,len(r['live'])-h) if r['live'][:h]==x['fix'][:h] else 0
            assert n==r['available'] and t.decode(r['live'],skip_special_tokens=False)==r['live_text']
            use=n>0 and b['key']=='local'
            w=.375/4 if use else .5/4
            exp={'demo':(len(x['demo']),w,0),'fix':(len(x['fix'])-k,w,k)}
            if use:
                assert r['teacher']==encode(x['teacher']) and r['teacher']!=r['prompt']
                exp['kl']=(n,.25/4,0)
        assert set(exp)==set(r).intersection(keys)
        for name,(n,coef,skip) in exp.items():
            y=r[name]
            assert y['n']==n and y['coef']==coef and len(y['norms'])==skip+n and math.isfinite(y['loss'])
            assert all(z==0 for z in y['norms'][:skip]) and all(math.isfinite(z) and z>0 for z in y['norms'][skip:])
            actual[name]+=n
            counted[name]+=1
            err=max(err,y['error'])
        assert sum(r[j]['coef'] for j in exp)==.25
    assert err<.012 and counted['fix']==(3 if b['smoke'] else 36)
    if b['key']=='local':assert counted['kl']>0
    for i,s in enumerate(steps):
        assert s['updated'] and s['base_equal'] and not s['teacher_gradients'] and s['batch']==i+1
        assert all(math.isfinite(s[k]) and s[k]>0 for k in ('grad','student_change','logit_delta','ce_norm'))
        assert s['kl_rows']==sum('kl' in x for x in records[4*i:4*i+4])
        assert (s['kl_norm']>0)==bool(s['kl_rows'])
    out=rows(v/'responses.jsonl')
    base=rows(A/'first_fit01/result/responses.jsonl')
    assert len(out)==(4 if b['smoke'] else 140)
    for y,a in zip(out,base[:len(out)],strict=True):
        assert all(y[k]==a[k] for k in ['id','prediction','prompt'])
        assert t.decode(y['tokens'],skip_special_tokens=True)==y['content'] and len(y['tokens'])<=192
    assert sha(ARCH/'gold.jsonl')==REFERENCE
    lookup={x['_key']:x['diagnosis'] for x in rows(ARCH/'gold.jsonl')}
    diag=measure([lookup[x['id']] for x in out],[x['prediction'] for x in out])
    cos=[s['cosine'] for s in steps if s['cosine'] is not None]
    return dict(teacher=BASE,student=sha(v/'adapter/adapter_model.safetensors'),tokens=actual,people=counted,
      min_grad=min(s['grad'] for s in steps),max_error=err,min_step=min(s['student_change'] for s in steps),
      cosine_count=len(cos),negative=sum(z<0 for z in cos),cosine=sum(cos)/len(cos) if cos else None,
      prefix_matches=sum(bool(x.get('available')) for x in records),kl_math=sum('kl' in z and y['kind']=='math' for z,y in zip(records,samples)),
      fixed_diagnosis=diag,dev=len(out),empty=sum(not y['content'].strip() for y in out),capped=sum(len(y['tokens'])==192 for y in out),
      text_sha=sha(v/'responses.jsonl'))
