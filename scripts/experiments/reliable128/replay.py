"""Verify M2u's previously recorded CE/KL inputs against the frozen material. CPU only."""
from . import *
from ..tutor_harness20.design import tokenizer, TOK
from collections import Counter
import math

EVIDENCE={42:'30除以人数，余数应该是5',78:'（1,11）和（11,1）算同一种装法',109:'那道题你用了“被除数 = 除数×商 + 余数”的关系，很快算出来了。'}

def measure(k,r,x,roll):
    p=encode(x['public'])
    t=encode(x['teacher'])
    a=ids(x['content'])+[151645]
    g,s=roll['gold'],roll['tokens']
    assert k==r['i'] and r['id']==x['id']==roll['id']
    assert p==roll['prompt'] and t==roll['teacher'] and a==g
    assert roll['input_shift_verified'] and roll['offsets']==[len(p)-1,len(t)-1]
    assert roll['keep']==[1]*len(g) and roll['kl_range']==[0,len(s)]
    assert len(s)<=192 and max(len(p)+len(a),len(t)+len(s))<=32768
    assert len(g)==len(roll['ce_gradient']) and len(s)==len(roll['kl_gradient'])
    assert all(z>0 and math.isfinite(z) for z in roll['ce_gradient']+roll['kl_gradient'])
    assert abs(roll['weight']-0.5)<1e-7
    assert abs(roll['loss']-roll['ce']-roll['weight']*roll['kl'])<1e-6
    assert roll['ce_error']<.012 and roll['kl_error']<.012
    v=dict(i=k,q=r['q'],public=len(p),teacher=len(t),gold=len(g),rollout=len(s),
            ce_positive=len(g),kl_positive=len(s),ce_error=roll['ce_error'],kl_error=roll['kl_error'],
            verified_causal_shift=roll['input_shift_verified'],gold_hash=digest(a),public_hash=digest(p),
            teacher_hash=digest(t),ce_offsets=[len(p)-1,len(p)-1+len(g)],kl_offsets=[len(p)-1,len(p)-1+len(s)],
            ref_offsets=[len(t)-1,len(t)-1+len(s)])
    if k in EVIDENCE:
        phrase=EVIDENCE[k]
        start=x['content'].index(phrase)
        end=start+len(phrase)
        enc=tokenizer().encode(x['content'],add_special_tokens=False)
        ix=[i for i,(a,b) in enumerate(enc.offsets) if a<end and b>start]
        assert ix and enc.ids+[151645]==g
        cg=[roll['ce_gradient'][j] for j in ix]
        v['examples']=dict(phrase=phrase,chars=[start,end],gold_slice=[min(ix),1+max(ix)],
                        ce_logit_slice=[len(p)-1+min(ix),len(p)+max(ix)],
                        tokens=len(ix),positive=sum(value>0 for value in cg),min_grad=min(cg),max_grad=max(cg))
    return v

def main():
    d=R/'replay01';d.mkdir(exist_ok=True)
    p=FIT.parent.parent
    train=p/'result/rollouts.jsonl'
    batch=p/'result/steps.jsonl'
    conf=read(FIT.parent/'bind.json')
    v=read(p/'verified.json'); done=read(p/'result/done.json')
    assert sha(FIT.parent/'bind.json')==v['bind']
    assert conf['key']=='equal' and not conf['smoke'] and conf['opening_multiplier']==1
    for name in ('fit.jsonl','learn.py','original.py','gpu.py'):
        assert conf['sha'][name]==sha(FIT.parent/name)
    rs={s.split()[1]:s.split()[0] for s in (p/'result.sha').read_text('utf8').splitlines()}
    for path in (train,batch,p/'result/done.json',p/'result/adapter/adapter_model.safetensors'):
        assert sha(path)==rs[path.relative_to(p).as_posix()]
    assert done['parent']==v['start']==conf['start'] and done['teacher']==v['teacher']==conf['teacher']
    assert done['student']==v['student']==rs['result/adapter/adapter_model.safetensors']
    assert done['student']!=done['parent'] and done['seed']==42 and v['teacher_frozen']
    all_steps=rows(batch)
    assert len(all_steps)==done['steps']==v['steps']==32
    assert all(u['base_equal'] and u['updated'] and u['logit_delta']>0 and u['active_groups']==4 for u in all_steps)
    payload=rows(FIT); raw=cases()
    byid={r['id']:r for r in rows(train)}
    assert len(byid)==len(raw)==len(payload)==128
    a=[measure(k,record,x,byid[x['id']]) for k,(record,x) in enumerate(zip(raw,payload,strict=True),1)]
    for fld,col in [('gold','ce_nonzero'),('rollout','kl_nonzero')]:
        assert sum(x[fld] for x in a)==v[col]
    proof=dict(n=len(a),ce=v['ce_nonzero'],kl=v['kl_nonzero'],previous_steps=32,previous_lr=done['lr'],
        original=FIT.as_posix(),fit=sha(FIT),log=sha(train),rollouts=train.as_posix(),tokenizer=sha(TOK),verified=sha(p/'verified.json'),
        code=sha(FIT.parent/'learn.py'),public_and_teacher_exact=True,measured_from='archived M2u only',
        previous_weight_delta_l2=v['delta_l2'],teacher_unchanged=v['teacher_frozen'],
        old_start=v['start'],old_adapter=v['student'],old_teacher=v['teacher'],
        new_training=False,results=freeze(d,'trace.jsonl',a),script=sha(Path(__file__)),
        note='起止为从0开始的半开区间。旧CE是示范正文加EOS，旧KL沿学生自采样。非零仅说明该位置有监督，不能推断哪句话改变了新模型输出。')
    freeze(d,'manifest.json',proof)
    print(proof['ce'],proof['kl'],[x['examples'] for x in a if 'examples' in x])

if __name__=='__main__':main()
