"""Explanatory replay of the directly supervised logits. No model is loaded or updated."""
import math, sys, zipfile, inspect
from collections import Counter
from pathlib import Path
import numpy as np
from . import R,TEACHER,START,sha,read,rows,lines,dump,inputs,qid
from .compare import contrast
from .adapt import E
from ..study_cards.bridge_opd import loss_fn


def coefficients(n,weight=.5):
    assert n>0 and math.isclose(weight,.5,rel_tol=0,abs_tol=3e-8)
    return np.array([3 if j<8 else 1 for j in range(n)],float)*weight/(4*(n+2*min(8,n)))


def proof():
    """Autodiff on tiny asymmetric distributions with the exact forward-KL implementation."""
    import torch
    torch.set_num_threads(1)
    path=Path(inspect.getfile(loss_fn))
    p=R/'clean_fit01/payload'
    files=read(p/'bind.json')['sha']
    for name in ('code.zip','learn.py'):
        assert sha(p/name)==read(R/'plan.json')['components'][name]==files[name]
    with zipfile.ZipFile(p/'code.zip') as bag:
        assert path.read_bytes()==bag.read('scripts/experiments/study_cards/bridge_opd.py')
    learn=(p/'learn.py').read_text('utf8')
    assert 'kl = bridge.loss_fn(y, ref, "forward")' in learn and '(kl * (weight / len(rows))).backward()' in learn
    assert '1 - 0.5 * mask.mean().item()' in learn
    result={}
    rng=torch.Generator().manual_seed(42)
    for n in (1,7,8,9,37,192):
        a,b,c=[torch.randn(n,13,generator=rng,requires_grad=True) for _ in range(3)]
        def gradient(teacher):
            loss=loss_fn(a,teacher,"forward")*.5/4
            g,t=torch.autograd.grad(loss,(a,teacher),allow_unused=True)
            assert t is None
            return g.double().numpy()
        u,v=gradient(b),gradient(c)
        prob=lambda z:z.detach().double().softmax(-1).numpy()
        expected=(prob(a)-prob(b))*coefficients(n)[:,None]
        delta=(prob(b)-prob(c))*coefficients(n)[:,None]
        err=max(float(abs(u-expected).max()),float(abs(v-u-delta).max()))
        assert err<5.e-8 and abs(coefficients(n).sum()-.125)<1e-12
        result[str(n)]=err
    return dict(checks=result,loss_code=sha(path),code_zip=files['code.zip'],learn=files['learn.py'],teacher_grad=False)


def decode(tag):
    j=R/tag
    meta=read(j/'verified.json')
    assert meta['forward']==128 and meta['parent']==TEACHER and not meta['updates']
    assert sha(j/'result/measurements.jsonl')==meta['sha']
    cfg=read(j/'payload/bind.json')
    assert sha(j/'payload/probe.jsonl')==cfg['sha']['probe.jsonl']
    return rows(j/'payload/probe.jsonl'),rows(j/'result/measurements.jsonl')


def summarize(data):
    bad=[r for r in data if r['risk'] not in ('无','未知')]
    assert bad and all(r['n'] for r in bad)
    n=len(bad)
    def s(k):return sum(x[k] for x in bad)
    ctr=[r['q'] for r in bad]
    delta={}
    for key in bad[0]['change']:
        fields={}
        for name in ('first_probability','span_probability','span_logp','gradient_shift','first_gradient_shift'):
            vec=np.array([a['change'][key][name] for a in bad])
            fields[name]=contrast(vec,np.zeros_like(vec),ctr)
        delta[key]=fields
    return dict(people=len(data),spans=n,questions=len(set(ctr)),positions=s('n'),head_tokens=s('early'),
                nonzero=s('positive'),head_spans=sum(bool(r['early']) for r in bad),
                ratios={part:float(np.mean([r['ratio'] for r in bad if group=='all' or not r['early']]))
                        for part,group in [('mean','all'),('outside','late')]},
                boundaries=list(map(int,np.quantile([x['start'] for x in bad],[0,.5,1],method='nearest'))),
                change=delta)


def analysis(primary,supplement=None):
    a,_,_=inputs()
    t=R/'clean_fit01'
    original=read(t/'verified.json')
    assert original['start']==START and original['teacher']==TEACHER and original['steps']==32
    f=t/'result/rollouts.jsonl'
    assert read(t/'returned.json')['files']['result/rollouts.jsonl']==sha(f)
    assert read(E/'locked.json')['boundaries']==sha(E/'boundaries.jsonl')
    steps=rows(t/'result/steps.jsonl')
    assert len(steps)==32 and all(x['active_groups']==4 and x['updated'] for x in steps)
    trials=[primary]+([supplement] if supplement else [])
    cues=[('math','clean'),('state','math'),('evolve','general'),('evolve','state')]
    if supplement:cues.extend([('process','plain'),('process','state')])
    records=[]
    arr=[decode(tag) for tag in trials]
    for j,(person,x,m) in enumerate(zip(a,rows(f),rows(E/'boundaries.jsonl'),strict=True)):
        seq=x['tokens'];n=len(seq)
        assert person['id']==x['id']==m['id'] and qid(person)==m['q'] and j+1==m['i']
        assert len(x['kl_gradient'])==n and x['keep']==[1]*len(x['gold'])
        coef=coefficients(n,x['weight'])
        assert math.isclose(x['loss'],x['ce']+x['weight']*x['kl'])
        cs={}
        for ins,out in arr:
            h=ins[j];l=out[j]
            assert h['id']==l['id']==x['id'] and h['sample']==seq and h['target']==x['gold'][:-1]
            assert l['conditions']['clean']['prompt']==x['teacher']
            if cs:assert cs['clean']==l['conditions']['clean']
            for name,v in l['conditions'].items():
                assert v['sample']['first']==len(v['prompt'])-1 and v['sample']['last']==len(v['prompt'])+n-2
                assert len(v['sample']['lp'])==n
                if name in cs:assert name=='clean'
                cs[name]=v
        row=dict(i=j+1,q=m['q'],risk=m['risk'],length=n,n=0,weight=x['weight'])
        if m['bad']:
            r=m['bad']
            b,e=r['start'],r['end']
            assert 0<=b<e<=n and seq[b:e]==r['token_ids'] and e-b==r['n']
            w=coef[b:e]
            clean=np.asarray(x['kl_gradient'][b:e])
            row.update(start=b+1,stop=e,fragment=r['fragment'],n=e-b,early=max(0,min(8,e)-b),
                positive=int(sum(clean>0)),ratio=float(np.mean(w)*4*n/x['weight']),change={})
            for left,right in cues:
                h,g=[np.asarray(cs[arm]['sample']['lp'][b:e]) for arm in (left,right)]
                d=np.exp(h)-np.exp(g)
                grad=-w*d
                row['change'][left+'-'+right]=dict(first_probability=float(d[0]),span_probability=float(d.mean()),
                    span_logp=float((h-g).mean()),gradient_shift=float(grad.mean()),
                    first_gradient_shift=float(grad[0]),positions=grad.tolist())
        else:assert m['risk'] in ('无','未知')
        records.append(row)
    assert len(records)==128 and sum(r['n']>0 for r in records)==56
    return records


def main(dest,primary,*more):
    assert dest.isalnum() and primary.startswith('probe_fit') and len(more)<=1
    assert not more or more[0].startswith('focus_fit')
    out=R/dest
    out.mkdir()
    exact=proof()
    records=analysis(primary,*more)
    all_=summarize(records)
    process=summarize([x for x in records if x['risk']=='过程'])
    assert all_['spans']==56 and process['spans']==20
    lines(out/'rows.jsonl',records)
    dump(out/'summary.json',dict(autodiff=exact,all=all_,process=process,groups=dict(Counter(r['risk'] for r in records)),
        files={x:sha(R/x/'verified.json') for x in [primary,*more,'clean_fit01']},
        script=sha(Path(__file__)),basis=sha(E/'boundaries.jsonl'),rows=sha(out/'rows.jsonl'),
        training=0,gpu=0,api=0,classification='Exploratory local calculation. No changes to the selection rule.'))
    for panel in (all_,process):print({k:v for k,v in panel.items() if k!='change'})


if __name__=='__main__':
    assert __debug__
    main(*sys.argv[1:])
