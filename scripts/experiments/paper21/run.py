"""Launch checked train and deployment protocol bundles."""
import sys,re,shutil,math,traceback
from . import BASE,P,PRIOR,DK,PORT,UUID,R,SRC,read,rows,lines,dump,sha,hidden,transport
from ..dk_teacher128 import PANEL,MATCH,qid
from ..opd_evolution_research.content_deck import ARCH,REFERENCE
from ..opd_evolution_research.endpoint import measure

def freeze():
    from ..tutor_loss20.panel import dry
    from ..dk_teacher128.checks import check_train
    key=dry()
    check_train(DK/'demo01','demo',False)
    assert sha(DK/'demo.jsonl')=='9af3ae27b9ea567fb320ad647dc9c1925cdcb4e696e617a51ae2f15cb4283d1a'
    assert sha(DK/'demo.jsonl')==sha(DK/'demo01/payload/fit.jsonl')
    dump(R/'plan.json',dict(base=BASE,fit=key['fit_ids'],dev=key['dev_ids'],fit_pool=420,seed=42,steps=32,lr=5e-5,batch=4,
        escalation=1600,expert_cap=128,judge_cap=1472,criteria=sha(R/'设计.md'),parent_plan=sha(PRIOR/'plan.json'),
        prior=sha(DK/'demo01/result/responses.jsonl'),sealed=False))

def fit_for(arm):
    fit=rows(P/'fit.jsonl')
    demos=rows(DK/'demo.jsonl')
    gold=rows(DK/'demo01/result/rollouts.jsonl')
    assert len(fit)==len(demos)==len(gold)==128
    if arm in ['demo','jointdk','optional']:
        assert sum(x['content']!=d['content'] for x,d in zip(fit,demos))==115
        for x,d,g in zip(fit,demos,gold):
            assert all(d[k]==x[k] for k in ('id','public','prediction')) and g['id']==x['id']
            x['content']=d['content']
            if arm=='demo':
                x.update(gold=g['tokens'],keep=[1]*len(g['tokens']))
        if arm=='optional':
            key='从中选与本题最相关的一题，准确说出两题共同的数学关系，'
            assert sum(v['teacher'][-1]['content'].count(key) for v in fit)==127
            for v in fit:
                z=v['teacher'][-1]
                z['content']=z['content'].replace(key,'')
    elif arm not in ['sdpo','critic','rewrite_control','scope','uniform']:
        from .extension import fit_extend
        fit=fit_extend(arm,fit)
    return fit

def package(arm,smoke,job):
    plan=read(R/'plan.json')
    assert plan['base']==BASE and plan['criteria']==sha(R/'设计.md') and plan['parent_plan']==sha(PRIOR/'plan.json')
    assert all(sha(P/k)==h for k,h in read(PRIOR/'plan.json')['input'].items())
    assert sha(DK/'demo.jsonl')=='9af3ae27b9ea567fb320ad647dc9c1925cdcb4e696e617a51ae2f15cb4283d1a'
    p=job/'payload'
    p.mkdir(parents=True)
    for n in ('code.zip','dev.jsonl','gpu.py','learn.py'):
        shutil.copyfile(P/n,p/('original.py' if n=='learn.py' else n))
    method=arm
    if arm in ('demo','oec','first','full'):
        shutil.copyfile(SRC/'train_ce.py',p/'learn.py')
    elif arm in ('sdpo','critic','rewrite_control'):
        shutil.copyfile(SRC.parent/'feedback21'/'learn.py',p/'learn.py')
        shutil.copyfile(SRC.parent/'feedback21'/'live.py',p/'base_live.py')
        shutil.copyfile(SRC/'review.py',p/'compact.py')
        shutil.copyfile(SRC/'ground.py',p/'live.py')
    elif arm in ('scope','uniform'):
        shutil.copyfile(SRC/'scope.py',p/'learn.py')
        src=rows(DK/'draft.jsonl')
        assert len(src)==128 and all(x['id']==y['id'] for x,y in zip(src,rows(P/'fit.jsonl')))
        lines(p/'diagnostic.jsonl',[dict(id=x['id'],body=x['content']) for x in src])
    else:
        method='forward'
        shutil.copyfile(PRIOR/'b1_fit01/payload/learn.py',p/'learn.py')
    for f in p.glob('*.py'):compile(f.read_text('utf8'),f.name,'exec')
    fit=fit_for(arm)
    assert [x['id'] for x in fit]==plan['fit']==read(PANEL)['fit']
    assert [x['id'] for x in rows(p/'dev.jsonl')]==plan['dev']
    assert all(all(x[k]==y[k] for k in ('public','prediction','id')) for x,y in zip(fit,rows(P/'fit.jsonl'),strict=True))
    lines(p/'fit.jsonl',fit)
    supplement={}
    if arm in ('first','full','oec'):
        from .extension import indices
        ii=indices(arm,fit)
        assert len(ii)==len(set(ii))==4 and any(0 in fit[i]['keep'] for i in ii)
        path=p/'gpu.py'
        prog=path.read_text('utf8')
        assert prog.count('fit = fit[:4]')==1
        prog=prog.replace('fit = fit[:4]', 'fit = [fit[i] for i in cfg["smoke_indices"]]')
        compile(prog,path.name,'exec')
        path.write_bytes(prog.encode())
        supplement=dict(smoke_indices=ii,expert=sha(R/'expert_binding.json'))
    cfg=dict(arm='joint',method=method,key=arm,smoke=smoke,parent=BASE,plan=sha(R/'plan.json'),sha={x.name:sha(x) for x in p.iterdir()},**supplement)
    dump(p/'bind.json',cfg)
    return cfg

def verify(job):
    p=job/'payload'
    cfg=read(p/'bind.json')
    assert all(sha(p/k)==v for k,v in cfg['sha'].items()) and cfg['plan']==sha(R/'plan.json')
    arm=cfg['key'];sm=cfg['smoke']
    assert read(job/'device.json')['uuid']==UUID
    assert read(job/'returned.json')['exit']==0 and all(sha(job/k)==v for k,v in read(job/'returned.json')['files'].items())
    v=job/'result'
    n=4 if sm else 128
    m=4 if sm else 140
    fit=rows(p/'fit.jsonl')
    assert fit==fit_for(arm)
    st=rows(v/'steps.jsonl')
    r=rows(v/'rollouts.jsonl')
    a=rows(v/'responses.jsonl')
    done=read(v/'done.json')
    assert done['teacher']==BASE and done['params']==392 and len(done['norms'])==196 and all(math.isfinite(x['frobenius']) and x['frobenius']>0 for x in done['norms'].values())
    assert len(st)==done['steps']==n//4 and len(a)==m and len(r)==n
    assert all(x['base_equal'] and x['updated'] and math.isfinite(x['grad']) and x['grad']>0 and x['logit_delta']>0 for x in st)
    base=rows(DK/'demo01/result/responses.jsonl')[:m]
    assert all(all(x[k]==y[k] for k in ('id','prediction','prompt')) for x,y in zip(a,base,strict=True))
    ctrl=rows(PRIOR/'b1_fit01/result/rollouts.jsonl')
    if sm and 'smoke_indices' in cfg:
        ctrl=[ctrl[i] for i in cfg['smoke_indices']]
        fit=[fit[i] for i in cfg['smoke_indices']]
    ctrl=ctrl[:n]
    assert all(x['id']==y['id'] and x['prompt']==y['prompt'] for x,y in zip(r,ctrl,strict=True))
    extra={}
    if arm in ('demo','oec','first','full'):
        for x,y in zip(r,fit[:n],strict=True):
            assert x['tokens']==y['gold'] and x['keep']==y['keep']
            assert max(x['ce_gradient'])>0 and all(k or g==0 for k,g in zip(x['keep'],x['ce_gradient'],strict=True))
        sup=st
        assert all(x['gradient_error']<.012 for x in r[:4])
    elif arm in ('scope','uniform'):
        from .scope_check import verify_scope
        extra=verify_scope(job)
        sup=st
    else:
        sup=rows(v/'supervision.jsonl')
        if arm in ('sdpo','critic','rewrite_control'):
            from ..feedback21.verify import verify_feedback
            from ..tutor_harness20.design import tokenizer
            from ..dk_teacher128.checks import check_train
            if (p/'compact.py').exists():
                from . import ground
                assert sha(p/'live.py')==sha(SRC/'ground.py') and sha(p/'compact.py')==sha(SRC/'review.py')
                assert sha(p/'base_live.py')==sha(SRC.parent/'feedback21'/'live.py')
                ground.install()
            elif (p/'base_live.py').exists():
                from . import review
                assert sha(p/'live.py')==sha(SRC/'review.py')
                assert sha(p/'base_live.py')==sha(SRC.parent/'feedback21'/'live.py')
                review.install()
            check_train(job,'joint',sm)
            extra=verify_feedback(job,tokenizer())
        else:
            ref=rows(DK/'demo01/result/rollouts.jsonl') if arm in ('jointdk','optional') else rows(DK/'continue01/result/rollouts.jsonl')
            assert all(x['gold']==y['tokens'] and x['keep']==[1]*len(x['gold']) and max(x['ce_gradient'])>0 and max(x['kl_gradient'])>0 for x,y in zip(r,ref[:n],strict=True))
            assert all(x['tokens']==y['tokens'] for x,y in zip(r[:4],ctrl[:4]))
            if arm=='jointdk':assert all(x['teacher']==y['teacher'] for x,y in zip(r,ctrl))
            if arm=='optional':
                from ..tutor_harness20.design import encode
                assert all(x['teacher']==encode(y['teacher']) for x,y in zip(r,fit[:n]))
            assert all(x['kd_norm']>0 and x['ce_norm']>0 for x in sup) and len(sup[0]['checks'])==4
    assert len(sup)==len(st) and all(x['student_change']>0 and x['teacher_gradients']==0 for x in sup)
    assert sha(ARCH/'gold.jsonl')==REFERENCE
    lookup={x['_key']:x['diagnosis'] for x in rows(ARCH/'gold.jsonl')}
    diag=measure([lookup[x['id']] for x in a],[x['prediction'] for x in a])
    report=dict(key=arm,smoke=sm,n=m,fit=n,steps=len(st),deterministic=True,sha=sha(v/'responses.jsonl'),extra=extra,
        unmodified_teacher=BASE,student=sha(v/'adapter/adapter_model.safetensors'),min_change=min(x['student_change'] for x in sup),
        grad_min=min(x['grad'] for x in st),diagnosis_fixed_offline=diag,same_as_demo=sum(x['tokens']==y['tokens'] for x,y in zip(a,base)),
        api=0,bind=sha(p/'bind.json'),empty=sum(not x['content'].strip() for x in a))
    if not (job/'verified.json').exists():dump(job/'verified.json',report)
    assert read(job/'verified.json')==report
    print(arm,n,report['student'],report['min_change'],report['same_as_demo'])

def launch(name):
    remote,batch=transport()
    match=re.fullmatch(r'([a-z_]+)_(smoke|fit)([0-9]+)',name)
    assert match
    arm,phase,num=match.groups()
    sm=phase=='smoke';job=R/name
    cfg=package(arm,sm,job) if not job.exists() else read(job/'payload/bind.json')
    assert cfg['key']==arm and cfg['smoke']==sm and cfg['plan']==sha(R/'plan.json')
    if not sm:
        prior=R/(arm+'_smoke'+num)
        verify(prior)
        if arm in ('sdpo','critic','rewrite_control'):
            assert read(prior/'verified.json')['extra']['intervention_observed']
        if arm in ('scope','uniform'):
            x=read(prior/'verified.json')['extra']
            assert 0<x['accepted']<x['ks']==12, 'both branches must be exercised'
            assert (x['nonuniform_replies']>0)==(arm=='scope')
        assert read(prior/'payload/bind.json')==dict(cfg,smoke=True)
    assert all(sha(job/'payload'/f)==v for f,v in cfg['sha'].items())
    batch.run_job(R,name,8500)
    verify(job)
if __name__=='__main__':
    hidden()
    for name in sys.argv[1:]:
        if name=='freeze':freeze()
        else:launch(name)
