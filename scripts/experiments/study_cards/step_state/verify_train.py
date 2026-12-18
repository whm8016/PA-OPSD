"""Independent CPU reassembly. Recompute KL, CE, legal derivatives and actual LoRA products in float64."""
import math,hashlib,json
from collections import Counter
import numpy as np
from scipy.special import log_softmax,softmax
from safetensors.numpy import load_file
from .transport import validate
from .launch_train import sources
from .action_score import verify,decode,summary
from .io import read,rows,lines,write,use,sha
from . import DIR,ROOT

def digest(d):
    h=hashlib.sha256()
    for k,x in sorted(d.items()):
        assert x.dtype==np.float32 and np.isfinite(x).all()
        h.update(k.encode());h.update(x.tobytes())
    return h.hexdigest()
def delta(a,b):
    assert set(a)==set(b) and len(a)==392
    n=sum(not np.array_equal(a[k],b[k]) for k in b)
    d2=sum(float(np.square(a[k].astype(float)-b[k]).sum()) for k in a)
    count=norm=0
    for k in a:
        if '.lora_A.' not in k:continue
        kk=k.replace('.lora_A.','.lora_B.')
        # Cross-check with three small trace sums, distinct from the concatenated factors on the GPU.
        def pair(d,c):
            u=d[kk].astype(float).T@c[kk].astype(float)
            v=d[k].astype(float)@c[k].astype(float).T
            return float((u*v).sum())
        v=(pair(a,a)+pair(b,b)-2*pair(a,b))*4
        assert v>-1e-9
        count+=int(v>1e-14)
        norm+=max(0.,v)
    assert count>0 and n>0
    return dict(changed=int(n),products=count,L2=math.sqrt(d2),product_L2=math.sqrt(norm))
def objective(d,labels,ce,w):
    a=np.array(d['student']);s=log_softmax(a,-1)
    y=np.array(labels)-[16,15,15]
    assert a.shape==(len(y),3,3) and d['weight']==w and not d['teacher_grad']
    if ce:
        q=np.eye(3)[y]
        loss=-np.take_along_axis(s,y[...,None],axis=-1).mean()
        assert d['teacher']==None
    else:
        z=log_softmax(d['teacher'],-1);q=np.exp(z)
        loss=np.mean(np.sum(q*(z-s),axis=-1))
    g=w*(np.exp(s)-q)/(3*len(y))
    real=np.array(d['grad'])
    assert np.isfinite(real).all() and d['n']==3*len(y)
    err=np.max(np.abs(real-g))
    assert err<1e-6 and abs(loss-d['loss'])<1e-5
    assert np.allclose(d['target'],q,atol=1e-6)
    return dict(error=float(err),direct=(np.linalg.norm(real,axis=2)>0).sum(axis=0).tolist(),
        l2=np.linalg.norm(real,axis=(0,2)).tolist(),mean_loss=float(loss))
def check_arm(source,arm,p,r,s,done,a,task,disc):
    sub=r/arm
    meta=read(sub/'summary.json')
    assert done['arms'][arm]==meta
    m=sub/'adapter_model.safetensors'
    assert sha(m)==meta['model_hash'] and meta['first']==digest(a)
    b=load_file(m);diff=delta(a,b)
    assert meta['last']==digest(b) and meta['first']!=meta['last']
    assert all(math.isclose(v,meta['update'][k],rel_tol=2e-6,abs_tol=1e-10) for k,v in diff.items())
    assert meta['teacher']==meta['teacher_after'] and meta['base_versions_unchanged']
    assert meta['seed']==s['rep'] and meta['n']==len(task)
    B=s['batch'];steps=rows(sub/'steps.jsonl')
    assert len(steps)==meta['steps'] and len(steps)*B==len(task)
    lam,method=s['arms'][arm]
    teach=s.get('guide',{}).get(arm,'teacher')
    grads={'ce':[],'kl':[]};sequences=[]
    for j,e in enumerate(steps):
        part=task[j*B:j*B+B]
        assert e['ids']==[x['i'] for x in part] and e['order']==[x['order'] for x in part] and e['step']==j+1
        assert e['sl']==[len(x['student']['ids']) for x in part] and e['tl']==[len(x[teach]['ids']) for x in part]
        assert e['source']==method and e['guide']==teach and e['lr']==meta['lr']==s['lr']
        assert e['tensors']>0 and math.isfinite(e['student_grad']) and e['student_grad']>0
        assert e['label']==[[15+int(v) for v in x['label']] for x in part]
        assert (lam>0)==('ce' in e) and (lam<1)==('kl' in e)
        if lam>0:grads['ce'].append(objective(e['ce'],e['label'],True,lam))
        if lam<1:
            grads['kl'].append(objective(e['kl'],e['label'],False,1-lam))
            assert np.isfinite(e['trace']).all() and np.array(e['trace']).shape==(B,3,5)
            if s['mode'].startswith('evolve'):
                k=e['kl']
                assert k['variant']==(arm if arm in ('reset','guard','slotblank','slotnote','hard') else 'aligned')
                assert k['student_prefix']==[x[:2] for x in e['sample']]
                assert k['teacher_prefix']==[x[:2] for x in (e['label'] if arm=='reset' else e['sample'])]
                if arm=='guard':
                    assert k['mask']==[x['forbid'] for x in part]
                    blocked=np.array(k['mask']);true=np.array(e['label'])-[16,15,15]
                    assert blocked.dtype==bool and not np.take_along_axis(blocked,true[...,None],axis=-1).any()
                    assert np.array_equal(np.where(blocked,-10000.,np.array(k['before'])),np.array(k['teacher']))
                elif arm in ('slotblank','slotnote'):
                    active=np.asarray([x['forbid'] for x in part],bool).any(-1)
                    assert np.array_equal(active,k['selected']) and not active[:,0].any()
                    assert np.isfinite(k['guided']).all() and np.isfinite(k['unmodified']).all()
                    assert np.array_equal(np.where(active[...,None],k['guided'],k['unmodified']),k['teacher'])
                elif arm=='hard':
                    v=np.eye(3)[np.array(e['label'])-[16,15,15]]
                    assert np.array_equal(np.where(v,0.,-10000.),k['teacher'])
                    assert np.array_equal(v,k['target']) and np.isfinite(k['discarded']).all()
                else:assert 'mask' not in k
            seq=np.array(e['sample'])-[16,15,15]
            assert np.all((seq>=0)&(seq<=2))
            sequences+=seq.tolist()
    grad={}
    for name,g in grads.items():
        if g:
            grad[name]=dict(direct=np.sum([x['direct'] for x in g],axis=0).tolist(),
               l2=np.linalg.norm(np.array([x['l2'] for x in g]),axis=0).tolist(),
               n=3*len(task),loss=float(np.mean([x['mean_loss'] for x in g])),error=max(x['error'] for x in g))
            assert min(grad[name]['direct'])>0
    preds=rows(sub/'discover.jsonl')
    for x,y in zip(disc,preds,strict=True):
        assert all(x[k]==y[k] for k in ('i','arm','order')) and len(x['ids'])==y['n']
        verify(y)
    stats=dict(steps=len(steps),start=meta['first'],end=meta['last'],update=diff,grad=grad,
           min_grad=min(x['student_grad'] for x in steps),max_grad=max(x['student_grad'] for x in steps),
           teacher_delta=0,actual_hash=sha(m),seconds=meta['seconds'],first_step=steps[0]['after'])
    return stats,sequences,preds

def run(out,source,folder,*previous):
    p,r,s,cfg,done=validate(folder)
    meta=read(use(source,'checks.json'))
    train=rows(p/'tasks.jsonl');disc=rows(p/'discover.jsonl')
    assert s['panel']==sha(use(source,'samples.jsonl')) and s['base']==done['base']
    assert s['arms']==meta['arms'] and s.get('guide',{})==meta.get('guide',{})
    recorded=sources()
    for f in ('policy_gpu.py','train_policy.py'):
        recorded[f]=ROOT/folder/'code'/f
    assert s['training_files']=={k:sha(f) for k,f in recorded.items()}
    assert all(s['files'][k]==v for k,v in s['training_files'].items())
    assert train==rows(use(source,'seed'+str(s['rep'])+'.jsonl'))[:s['n']]
    assert disc==rows(use(source,'discover.jsonl'))[:s['discover']]
    assert all(x['arm']=='public' for x in disc)
    if s['mode'].startswith('evolve'):
        base=ROOT/s['parent']/'result/live/adapter_model.safetensors'
        assert sha(base)==s['origin_sha']
    else:base=r/'initial.safetensors'
    a=load_file(base)
    data=read(r/'trainable.json')
    assert digest(a)==data['start'] and len(data['keys'])==392 and data['rank']==4
    assert data['script']==s['training_files']['v3.py'] and data['parameters']==sum(x.size for x in a.values())
    summary0={};codes={};predictions=[];agree=None
    for arm in s['arms']:
        z,seq,pred=check_arm(source,arm,p,r,s,done,a,train,disc)
        codes[arm]=np.array(seq)
        summary0[arm]=z
        predictions.extend([dict(x,arm=arm) for x in pred])
        print(arm,z['steps'],z['update'],z['teacher_delta'],{k:g['direct'] for k,g in z['grad'].items()},flush=True)
    if 'off' in codes and 'live' in codes:
        pair=[rows(r/arm/'steps.jsonl')[0] for arm in ('off','live')]
        assert all(pair[0][k]==pair[1][k] for k in ('ce','kl','trace','sample','student_grad','after'))
        diff=codes['live']!=codes['off']
        agree=dict(equal_first_step=True,actions_changed=int(diff.any(1).sum()),prefix2=int(diff[:,0].sum()),prefix3=int(diff[:,:2].any(1).sum()))
    if s['mode'].startswith('evolve'):
        firsts={k:rows(r/k/'steps.jsonl')[0] for k in summary0}
        anchor=next(iter(firsts.values()))
        assert all(a['ce']['student']==anchor['ce']['student'] for a in firsts.values())
        assert all(a['sample']==anchor['sample'] for a in firsts.values() if 'sample' in a)
        if 'slotnote' in firsts:
            assert s['extra']==sha(ROOT/'局部纠错补充约定.md')==meta['extra']
            old=read(use(meta['panel'],'checks.json'))
            assert train==rows(use(meta['panel'],'seed'+str(s['rep'])+'.jsonl'))[:s['n']]
            assert all(s[k]==old[k] for k in ('rank','batch','lr','key','note'))
            assert firsts['slotnote']['tl']==firsts['slotblank']['tl']
            assert np.array(firsts['slotnote']['kl']['selected']).any()
            assert firsts['slotnote']['kl']['unmodified']==firsts['slotblank']['kl']['unmodified']==firsts['hard']['kl']['discarded']
            assert firsts['slotnote']['kl']['selected']==firsts['slotblank']['kl']['selected']
            # Compare the extra arms against the exact paired original first step.
            baseline=meta['baseline'][str(s['rep'])]
            earlier=read(use(baseline,'verified.json'))
            assert earlier['seed']==s['rep'] and earlier['mode']=='evolve' and earlier['passed']
            prev_dir=validate(earlier['source'])[1]
            for ar,local,field in [('continuation','slotnote','unmodified'),('blank','slotblank','guided'),('note','slotnote','guided')]:
                row=rows(prev_dir/ar/'steps.jsonl')[0]
                assert all(row[h]==firsts[local][h] for h in ('sample','label','ce','trace','order','ids'))
                assert row['kl']['teacher']==firsts[local]['kl'][field]
                assert row['kl']['student']==firsts[local]['kl']['student']
        if 'guard' in firsts:
            assert np.array_equal(firsts['guard']['kl']['before'],firsts['blank']['kl']['teacher'])
            assert np.array(firsts['guard']['kl']['mask']).any()
            if 'note' in firsts:assert firsts['note']['tl']==firsts['blank']['tl']
    if previous:
        before=read(use(previous[0],'verified.json'))
        assert before['training_files']==s['training_files']
        if before['seed']==s['rep']:
            for arm,t in summary0.items():assert t['first_step']==before['arms'][arm]['first_step']
    assert sum(x['steps'] for x in summary0.values())==done['updates']
    parts={x['i']:x for x in rows(use(meta['source'],'samples.jsonl'))}
    keep=[parts[x['i']] for x in disc if x['order']==0]
    assert all(x['part']=='discover' for x in keep)
    cases=decode(keep,predictions,list(s['arms']))
    stat=summary(cases,[])
    lines(out/'samples.jsonl',cases)
    write(out/'discovery.json',stat)
    if s['mode'].endswith('smoke'):
        shift=read(r/'shift.json')
        m=max(e['delta'] for lst in shift.values() for e in lst)
        assert m<1
    else:m=None
    write(out/'verified.json',dict(mode=s['mode'],training_files=s['training_files'],peak=done['peak'],parameters=data['parameters'],
           passed=True,seed=s['rep'],panel=s['panel'],arms=summary0,steps=done['updates'],paired=agree,
           teacher='fixed base',shift_check=m,source=folder,api=0))
    print('pass',done['updates'],s['rep'],agree,m)
