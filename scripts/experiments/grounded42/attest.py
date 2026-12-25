"""Local-only cross-check of the archived adapter updates, labels, scoring, and paired evidence."""
import sys,math
from collections import Counter
import numpy as np
from . import R,G,J,SRC,START,TEACHER,read,rows,sha,dump,CE,inputs,EOS
from .verify import verify
from .judge import job,check_budget,T,C,ledger,CFG
from .compare import load_scores,annotations,groups,flags
from .run import plan
from .readout import key
from ..dk_joint42.analysis import matrix,NAMES

LABELS={'start':'续训起点','a':'专家稿 + OPSD','b':'旧稿 + OPSD','rawce':'旧稿只做 CE',
        'clean':'修订稿 + OPSD','cleance':'修订稿只做 CE','trim':'截短旧稿 + OPSD',
        'math':'再加数学','state':'再加状态','evolve':'再加经验','process':'再加过程提醒'}

def movement(folder):
    """Recompute total effective LoRA movement in CPU double using two QR factorizations."""
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    initial=G/'uniform/adapter/adapter_model.safetensors'
    output=folder/'result/adapter/adapter_model.safetensors'
    assert sha(initial)==START and sha(output)==read(folder/'verified.json')['student']
    info=read(folder/'result/done.json')
    assert info['teacher']==TEACHER and info['parent']==START and info['student']==sha(output)
    meta=read(folder/'result/adapter/adapter_config.json')
    assert meta['r']==8 and meta['lora_alpha']==16 and len(set(meta['target_modules']))==7
    assert meta['bias']=='none' and not meta.get('use_rslora') and not meta.get('use_dora')
    a,b=load_file(initial),load_file(output)
    assert len(a)==392 and b.keys()==a.keys() and all(a[k].shape==b[k].shape and not torch.equal(a[k],b[k]) for k in a)
    assert sum(a[k].numel() for k in a)==20185088
    factor=0;effective=0;num=0;err=0
    for k in a:
        factor+=(a[k].double()-b[k].double()).square().sum().item()
        if '.lora_A.' not in k:continue
        name=k.split('.lora_A.')[0]
        kb=k.replace('.lora_A.','.lora_B.')
        # QR on the two low-rank factors. Orthogonal multipliers preserve Frobenius norm.
        left=torch.cat([b[kb],-a[kb]],dim=1).double()
        right=torch.cat([b[k],a[k]],dim=0).double()
        u=torch.linalg.qr(left,mode='r').R
        v=torch.linalg.qr(right.T,mode='r').R
        norm=2*float(torch.linalg.matrix_norm(u@v.T))
        expected=info['norms'][name]['frobenius']
        err=max(err,abs(norm-expected))
        assert math.isclose(norm,expected,rel_tol=1e-7,abs_tol=1e-9)
        effective+=norm**2;num+=1
    assert num==196
    return dict(layers=num,tensors=len(a),max_difference=err,factor_l2=math.sqrt(factor),effective_l2=math.sqrt(effective),
                file=output.as_posix(),before=START,after=sha(output))

def first(rows_,arm):
    base=rows(J/'b02/result/rollouts.jsonl')[:4]
    now=rows_[:4]
    assert len(now)==4
    assert all(v['prompt']==o['prompt'] and v['id']==o['id'] for v,o in zip(now,base,strict=True))
    if arm in CE:
        assert all(x['gradient_error']<.012 for x in now)
        return dict(analytic_max=max(x['gradient_error'] for x in now))
    assert all(v['tokens']==o['tokens'] for v,o in zip(now,base,strict=True))
    output={'matches_B_samples':4}
    if arm!='clean' and arm!='trim':
        main=rows(R/'clean_fit01/result/rollouts.jsonl')[:4]
        for x,y in zip(now,main,strict=True):
            assert x['tokens']==y['tokens'] and x['teacher']!=y['teacher'] and x['ce_gradient']==y['ce_gradient']
            assert x['ce']==y['ce'] and x['gold']==y['gold']
        output['ce_identical']=4
        output['online_kl_changed']=sum(x['kl']!=y['kl'] for x,y in zip(now,main,strict=True))
        output['norm_changed']=sum(ax!=ay for x,y in zip(now,main,strict=True)
                                   for ax,ay in zip(x['kl_gradient'],y['kl_gradient'],strict=True))
        output['positions']=sum(len(x['tokens']) for x in now)
    else:
        assert all(x['teacher']==y['teacher'] and x['kl_gradient']==y['kl_gradient'] for x,y in zip(now,base,strict=True))
        output['kl_identical_B']=4
    return output

def training(k):
    loc=job(k)
    sm=loc.parent/loc.name.replace('_fit','_smoke')
    a=verify(sm);b=verify(loc)
    assert a['steps']==1 and b['first_replayed'] and a['step1']==b['step1']
    assert a['teacher_frozen'] and b['teacher_frozen'] and a['l2']>0 and b['l2']>0
    rollout=rows(loc/'result/rollouts.jsonl')
    if k in CE:assert all(v['tokens'][-1]==EOS for v in rollout)
    one=first(rollout,k)
    moves=movement(loc)
    assert abs(moves['effective_l2']-b['l2'])<1e-7
    cfg=read(loc/'result/done.json')
    assert cfg['steps']==32 and cfg['params']==392 and cfg['seed']==42
    return dict(technical=a,formal=b,first=one,weights=moves,peak=cfg['peak'],hardware=cfg['gpu'],torch=cfg['torch'],
                job=loc.name,smoke=sm.name,files={p.name:sha(p/'verified.json') for p in [sm,loc]})

def outputs(out):
    data=read(out/'stats.json')
    assert data['provider']==CFG and data['answers']==sha(out/'answers.jsonl')
    names=data['groups']
    y=rows(out/'answers.jsonl')
    _,_,dev=inputs()
    assert [v['id'] for v in y]==[v['id'] for v in dev] and len(y)==140
    scores,links=load_scores(names,dev)
    marks,_,proof=annotations(names,dev)
    assert links==data['scored'] and proof==data['annotations'] and set(marks)==set(names)
    q,parts=groups(dev,read(R/'targets/exposure.json'))
    assert data['cohorts']=={k:int(v.sum()) for k,v in parts.items()}
    official={k:matrix(s) for k,s in scores.items()}
    for k in names:
        local=Counter()
        gen=rows(key(k))
        assert sha(key(k))==data['stats'][k]['sha']
        for j,v in enumerate(y):
            assert v[k]['content']==gen[j]['content'] and v[k]['tokens']==len(gen[j]['tokens'])
            assert marks[k][j]==v[k]['mark'] and marks[k][j]['id']==v['id']
            assert v[k]['scores']==(scores[k][j]['scores'] if k in scores else None)
            local.update(flags(marks[k][j]['code']))
        assert dict(local)==data['stats'][k]['local']
        if k in official:
            for c,s in enumerate(NAMES):
                arr=official[k][:,c]
                expected=data['stats'][k]['mean'][s]
                if expected is None:assert not np.isfinite(arr).any()
                else:assert abs(np.nanmean(arr)-expected)<1e-9
    for name,b in data['pairs'].items():
        a,k=name.split('-')
        d=official[a][:,0]-official[k][:,0]
        for sub,p in [('mean4',np.ones(len(y),dtype=bool)),*parts.items()]:
            z=b[sub];values=d[p]
            assert z['n']==len(values)
            assert z['compared']==int(np.isfinite(values).sum())
            if np.isfinite(values).all():
                assert abs(z['mean']-float(values.mean()))<1e-10
                assert [z['win'],z['tie'],z['loss']]==[int(v.sum()) for v in (values>0,values==0,values<0)]
    n,r=check_budget()
    assert data['calls']==n+128 and data['retries']==r and n<=872 and r<=32
    assert data['content']==ledger(C) and data['teacher']==ledger(T)
    return data

def main(tag,folder):
    assert tag.isalnum() and folder.isalnum()
    dest=R/folder
    dest.mkdir()
    plan()
    out=R/tag
    d=outputs(out)
    info={k:training(k) for k in d['groups'][3:]}
    for k,v in info.items():
        assert v['formal']['sha']==d['stats'][k]['sha']
        dump(dest/(k+'.json'),v)
    if 'clean' in info and 'cleance' in info:
        for a,b in [('clean','cleance'),('rawce','b')]:
            a1=rows(job(a)/'result/rollouts.jsonl')[:4]
            b1=rows((job(b) if b!='b' else J/'b02')/'result/rollouts.jsonl')[:4]
            for u,v in zip(a1,b1,strict=True):
                assert (u['gold'] if a=='clean' else u['tokens'])==(v['gold'] if b=='b' else v['tokens'])
                assert u['prompt']==v['prompt']
                mixed,pure=(u,v) if a=='clean' else (v,u)
                assert abs(mixed['ce']*2-pure['loss'])<2e-5
                assert np.allclose(np.array(mixed['ce_gradient'])*2,pure['ce_gradient'],rtol=.014,atol=1e-7)
    weights=[v['formal']['student'] for v in info.values()]
    first_steps=[v['formal']['step1']['weights_sha256'] for v in info.values()]
    assert len(set(weights))==len(weights)
    assert all(x['formal']['diagnosis_fixed_offline']==info['rawce']['formal']['diagnosis_fixed_offline'] for x in info.values())
    report=dict(evidence={k:sha(dest/(k+'.json')) for k in info},stats=sha(out/'stats.json'),tag=tag,
       pairs=len(d['pairs']),answers=140*len(d['groups']),judged=140*len(d['scored']),checksums=len(set(first_steps)),
       groups=d['groups'],official=d['provider'],calls=d['calls'],retries=d['retries'],program=sha(SRC/'attest.py'))
    dump(dest/'verified.json',report)
    print(report)
if __name__=='__main__':main(*sys.argv[1:])
