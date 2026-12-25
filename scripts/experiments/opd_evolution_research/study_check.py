"""Independent host-side audit. No remote scorer or privileged generation for the readout."""
from .common import *
from .endpoint import measure
from .study import schedule
from .free import parent
from collections import defaultdict
import math,statistics

def weightpath(pointer):
    return ROOT/pointer['trial']/'result'/pointer['key'] if 'trial' in pointer else PARENT/'adapter'

def recheck(pointer,start):
    import numpy as np
    from safetensors import safe_open
    for obj in (pointer,start):
        assert all(sha(weightpath(obj)/k)==h for k,h in obj['files'].items())
    h=hashlib.sha256();before=hashlib.sha256();norm=eff=count=products=0
    def add(s,k,v):
        assert v.dtype.name=='float32'
        s.update(k.replace('.weight','.default.weight').encode())
        s.update(v.tobytes())
    with safe_open(str(weightpath(pointer)/'adapter_model.safetensors'),framework='np') as f, \
         safe_open(str(weightpath(start)/'adapter_model.safetensors'),framework='np') as g:
        assert len(f.keys())==392 and sorted(f.keys())==sorted(g.keys())
        for k in sorted(f.keys()):
            v=f.get_tensor(k);w=g.get_tensor(k)
            assert v.shape==w.shape and np.isfinite(v).all()
            add(h,k,v);add(before,k,w)
            sq=float(np.square(v-w,dtype='float64').sum())
            norm+=sq;count+=int(sq>0)
            if '.lora_A.' in k:
                b=k.replace('.lora_A.','.lora_B.')
                a=np.concatenate((v,w)).astype('float64')
                z=np.concatenate((f.get_tensor(b),-g.get_tensor(b)),axis=1).astype('float64')
                assert a.shape[0]==z.shape[1]==16
                gram=lambda a:np.einsum('ik,jk->ij',a,a)
                d=4*float((gram(a)*gram(z.T)).sum())
                assert d>0
                eff+=d;products+=1
    assert h.hexdigest()==pointer['weights'] and before.hexdigest()==start['weights']!=pointer['weights']
    q=pointer['change']
    assert products==q['active_products']==196 and q['updated']==count==392
    assert math.isclose(q['l2'],norm**.5,rel_tol=1e-5)
    assert math.isclose(q['effective_l2'],eff**.5,rel_tol=1e-5)
    return dict(l2=norm**.5,effective_l2=eff**.5,tensors=count,products=products)

def public_short(out,r,arms,seed,data,draw,cfg,phase):
    refs={z['id']:z for z in rows(seal(BASE/'step_state_20261218_r1/diagnosis01/samples.jsonl'))[:420]}
    src=rows(r/'public_read.jsonl')
    gold=[];parsed=[];entries=[];seen={};predictions={}
    for x in src:
        idx=x['idx'];b=data[idx];t=x['tokens'];y=x['content']
        assert x['prompt']==b['public']['ids'] and idx==draw[x['position']]
        assert x['params']['max_new_tokens']==96 and not x['params']['do_sample']
        assert x['ended']==(t[-1] in cfg['stops']) and (x['ended'] or len(t)==96)
        assert tokenizer().decode(t,skip_special_tokens=True)==y
        assert (x['key'],idx) not in seen
        seen[x['key'],idx]=t
        a=refs[b['id']]
        assert a['q']==b['q'] and a['index']+1==b['u']
        label=b['public']['messages'][1]['content'].split('\n预测诊断：')[1].splitlines()[0]
        assert label==x['prediction']==b['prediction']
        # The external classifier is unchanged. Join its actual readout, no content-based relabeling.
        # Only the two requested endpoints are read at this step. No simulated Memory or Reason.
        strategy=b['public']['messages'][1]['content'].split('\n教学策略：')[1].splitlines()[0]
        answer=dict(diagnosis=label,strategy=strategy,content=y)
        generated=json.loads(json.dumps(answer,ensure_ascii=False))
        predictions[idx]=(a['gold'],generated.get('diagnosis'))
        entries.append(dict(idx=idx,u=b['u'],q=b['q'],model=x['key'],gold=a['gold'],reply=generated,
                     empty=not y.strip(),ended=x['ended']))
    assert len(entries)==len(draw)*len(arms)*2
    for j in draw:
        gold.append(predictions[j][0]);parsed.append(predictions[j][1])
        assert len({tuple(seen[a+'_'+seed+'_before',j]) for a in arms})==1
        for a in arms:assert (a+'_'+seed+'_after',j) in seen
    lines(out/'readback.jsonl',entries)
    return dict(scope='诊断单项离线复核，固定前置预测，短批训练人每人只计一次',scores=measure(gold,parsed),
           generations=len(entries),empty=sum(x['empty'] for x in entries),cap=sum(not x['ended'] for x in entries),api=0)

def run(out,stage):
    spec,r,cfg,done=audit_gpu(stage)
    gate=read(use(spec['decision'],'decision.json'))
    assert gate['gate']==spec['gate'] and not gate['pending'] and gate['plan']==spec['plan']
    assert spec['scope']=='tutor_steps' and spec['entry']=='cycles.py tutor-steps'
    assert spec['teacher_mode']==done['teacher_mode']==read(use(spec['gate'],'gate.json'))['teacher']
    assert cfg['training'] and cfg['trainable']==20185088 and cfg['checkpoint'] and cfg['dropout']==0
    assert cfg['attention']=='sdpa' and cfg['dtype']=='bf16' and cfg['modules']==196
    assert spec['snapshot']==parent_check()==done['teacher']
    assert spec['proof']==sha(use(spec['freeze'],'ready.json')) and spec['plan']==sha(ROOT/'两代试训约定.md')
    pin=read(use(spec['freeze'],'ready.json'))
    assert all(spec['files'][k]==h for k,h in pin['files'].items())
    assert spec['lr']==.00005 and spec['clip']==1 and spec['ce']==.5
    phase=spec['phase'];first=phase in ('first','material');short=spec['mode']=='short';seed=spec['policy_seed']
    arms=spec['arms']
    assert arms=={'first':['ce','fixed','live'],'material':['fixed','live'],'second':['continue','neutral','lesson']}[phase]
    assert spec['batch']==4 and spec['epochs']==1 and spec['cap']==224
    orig=rows(use(spec['source'],'tasks.jsonl'))
    if phase=='material':
        from .materials import PLAN,control
        assert spec['material_plan']==sha(ROOT/PLAN)
        orig=control(spec['experience'],spec['source'],spec['freeze'],spec['decision'])
    data={z['idx']:z for z in orig}
    assert sorted(data)==read(use('roles01','info.json'))['fit']
    batches=schedule(orig,int(seed)+(0 if first else 10000),4,1)[:2 if short else 8]
    assert spec['order']=={seed:batches}
    start=spec['parents'][seed]
    if first:assert start==parent()
    else:
        exp=spec['experience']
        assert read(use(exp,'admit.json'))['parent']==start
        other={z['idx']:z['teachers'] for z in rows(use(exp,'teaching.jsonl'))}
    real={z['idx']:z for z in rows(ROOT/stage/'payload/tasks.jsonl')}
    assert len(real)==spec['size']==4*len(batches)
    for i,x in real.items():
        z=dict(data[i],id=None);origtea=z.pop('teacher')
        z['teachers']=dict.fromkeys(arms,origtea) if first else other[i]
        assert z==x
        assert x['target']==encode(x['example'])+[151645] and 0<x['cut']<len(x['target'])-1
        for v in [x['public'],*x['teachers'].values()]:
            assert prompt(v['messages'])==v['ids'] and len(v['ids'])+224<=4096
    step=rows(r/'steps.jsonl');draft=rows(r/'rollouts.jsonl')
    assert len(step)==spec['planned_updates']==done['updates']==len(arms)*len(batches)
    assert len(draft)==4*len(step)
    assert set(done['models'])=={f'{a}_{seed}' for a in arms}
    weights={};review={};examples=[];mix=defaultdict(list)
    for arm in arms:
        key=arm+'_'+seed;end=done['models'][key]
        assert end['trial']==stage and end['parent']==start['weights'] and end['updates']==len(batches)
        weights[key]={k:end[k] for k in ('trial','key','weights','files')}
        total=recheck(end,start)
        prev=start['weights'];runs=[];grad=[];track=[];relative=[];locs=[];drift=[];checks=[];active=[]
        for j,b in enumerate(batches,1):
            event,=[x for x in step if x['key']==key and x['step']==j]
            assert event['before']==prev!=event['after'] and event['teacher']==spec['snapshot']
            assert event['teacher_drift']==0 and event['student_drift']>0 and event['lr']==spec['lr']
            assert len(event['grads'])==392 and event['active']==sum(x>0 for x in event['grads'].values())
            assert math.isclose(sum(x*x for x in event['grads'].values())**.5,event['norm'],rel_tol=1e-4) and event['norm']>0
            drift.append(event['student_drift']);grad.append(event['norm']);active.append(event['active'])
            part=[x for x in draft if x['key']==key and x['step']==j]
            assert [x['idx'] for x in part]==b['ids']
            assert math.isclose(statistics.mean(x['loss'] for x in part),event['loss'],abs_tol=1e-7)
            for n,x in enumerate(part):
                z=real[x['idx']];y=x['tokens'];t=x['target']
                assert x['teacher_mode']==spec['teacher_mode'] and x['arm']==arm and x['seed']==event['seed']==b['draw']
                assert x['student']==prev and x['frozen']==spec['snapshot']
                assert x['generator']==(spec['snapshot'] if arm in ('ce','fixed') else prev)
                assert x['q']==z['q'] and x['u']==z['u'] and t==z['target']
                assert x['prompt']==z['public']['ids'] and x['teacher']==z['teachers'][arm]['ids']
                assert x['offsets']==[len(x['prompt'])-1,len(x['teacher'])-1]
                assert x['ended']==(y[-1] in cfg['stops']) and not set(y[:-1])&set(cfg['stops'])
                assert len(y)<=224 and (x['ended'] or len(y)==224) and tokenizer().decode(y,skip_special_tokens=True)==x['content']
                for stream in ['student_logp','teacher_logp']:
                    assert len(x[stream])==len(y) and all(math.isfinite(v) and v<=0 for v in x[stream])
                a=1 if arm=='ce' else .5
                assert x['a']==a and x['ce']>0 and x['kl']>=-1.e-4
                assert math.isclose(a*x['ce']+(1-a)*x['kl'],x['loss'],abs_tol=1.e-7)
                assert (x['kl_grad'] is None)==(a==1)
                for length,d in [(len(t),x['ce_grad']),(len(y),x['kl_grad'])]:
                    if d is not None:
                        assert d['rel']<.001 and len(d['norms'])==length
                        assert d['active']==sum(v>0 for v in d['norms'])>0
                        relative.append(d['rel'])
                h=x['ce_grad']['norms'];split=z['cut']
                ce=[sum(v>0 for v in h[:split]),sum(v>0 for v in h[split:-1]),int(h[-1]>0)]
                assert ce[0]>0 and ce[1]>0
                st=x['probes']
                if n==0:
                    dec=st['decomp']
                    assert dec['ce']>0 and (dec['kl']>0)==(a<1)
                    track.append(dec)
                if n==0 and j==1:
                    for field,k,size in [('ce',0,len(t)),('draft',0,len(y)),('teacher',1,len(y))]:
                        q=st[field]
                        assert q['n']==size and q['start']==x['offsets'][k] and q['shift_error']==0 and q['negative']>1
                        checks.append(q['negative'])
                d=dict(key=key,step=j,idx=z['idx'],q=z['q'],u=z['u'],ended=x['ended'],ce=len(t),kl=len(y) if a<1 else 0,
                       step_tokens=split,ask_tokens=len(t)-1-split,grad_step=ce[0],grad_ask=ce[1],grad_eos=ce[2],
                       grad_kl=(x['kl_grad'] or {}).get('active',0),size=len(y),ce_loss=x['ce'],kl_loss=x['kl'],empty=not x['content'].strip())
                runs.append(d);examples.append(d);mix[z['idx']].append(x)
            prev=event['after']
        assert prev==end['weights']
        counts={k:sum(int(v[k]) for v in runs) for k in ('ce','kl','step_tokens','ask_tokens','grad_step','grad_ask','grad_eos','grad_kl','size','ended','empty')}
        review[key]=dict(n=len(runs),negative_min=min(checks),grad_error=max(relative),steps=len(batches),tokens=counts,
                      start=start['weights'],end=prev,delta=total,drift=drift,grads=grad,active=active,first_per_batch=track)
    changes=[]
    for group in mix.values():
        assert [x['arm'] for x in group]==arms
        if phase=='first':assert group[0]['tokens']==group[1]['tokens']
        if group[0]['step']==1:assert all(a['tokens']==group[0]['tokens'] for a in group)
        changes.append(int(group[-2]['tokens']!=group[-1]['tokens']))
    if first:
        assert [s['after'] for s in step if s['step']==1 and s['arm']=='fixed']==[s['after'] for s in step if s['step']==1 and s['arm']=='live']
        assert sum(changes)>0
    public=public_short(out,r,arms,seed,data,batches[0]['ids'],cfg,phase) if short else None
    lines(out/'samples.jsonl',examples);write(out/'weights.json',weights)
    report=dict(ok=True,stage=stage,phase=phase,mode=spec['mode'],freeze=spec['freeze'],gate=spec['gate'],seed=seed,
        teacher_mode=spec['teacher_mode'],updates=len(step),api=0,models=review,teacher=done['teacher'],public=public,changed=sum(changes),
        seconds=done['seconds'],peak=done['peak'],commit=done['commit'])
    if phase=='material':
        from .materials import align_specimens
        proof=read(use(spec['experience'],'info.json'))['refs'][seed]
        report['material_checked']=align_specimens(out,proof,report)
        report['material_plan']=spec['material_plan']
    write(out/'verified.json',report)
    print(stage,sum(changes),done['seconds'],done['peak'])
    for k,v in review.items():print(k,v['tokens'],v['delta'],v['grad_error'])
    if public:print(public)
