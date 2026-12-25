"""Observed-prefix intervention, checked against the actual first generation KL teacher."""
from .common import *
from .score import category,paired
from .exposure import covered
from collections import defaultdict,Counter
import math
PLAN='原训练形状复核.md'
def source(seen):
    proof=read(use(seen,'info.json'))
    ref=read(use(proof['train'],'verified.json'));probe=read(use(proof['probe'],'verified.json'))
    assert ref['phase']=='first' and ref['seed']=='42' and ref['mode']=='formal' and probe['mode']=='full'
    p,d,_,_=audit_gpu(ref['stage']);q,r,_,_=audit_gpu(probe['source'])
    assert p['snapshot']==q['snapshot']==ref['teacher'] and p['batch']==4
    assert p['files']['tutor_steps.py']==sha(DIR/'tutor_steps.py')
    drafts={z['idx']:z for z in rows(d/'rollouts.jsonl') if z['arm']=='live'}
    ledger={z['idx']:z for z in rows(use(seen,'samples.jsonl'))}
    pairs={(z['idx'],z['arm']):z for z in rows(r/'scores.jsonl') if z['k']=='at'}
    cases=[]
    for x in rows(use(probe['origin'],'tasks.jsonl')):
        i=x['idx'];v=drafts[i];e=ledger[i];h=x['prompts'];w=v['tokens'];a=x['cuts']['at'];b=len(a)
        assert v['q']==x['q']==e['q'] and v['prompt']==h['P']['ids'] and v['teacher']==h['M']['ids']
        assert v['tokens'][:b]==a and len(v['teacher_logp'])==len(w)==len(v['kl_grad']['norms'])
        assert v['a']==.5 and v['frozen']==ref['teacher'] and v['generator']==v['student']
        assert len(h['M']['ids'])==len(h['N']['ids'])==len(h['S']['ids'])
        assert all(prompt(t['messages'])==t['ids'] for t in h.values())
        assert max(len(h['M']['ids']),len(h['P']['ids']))+max(b+len(x['answers'][0]),len(w))<=4096
        assert x['positive'] in [0,1] and e['observed']==covered(w,b,x['answers'][0])[e['split']]
        cases.append(dict(x,words=w))
    assert len(cases)==28 and sum(len(x['words']) for x in cases)==2921
    return cases,drafts,ledger,pairs

def prepare(out,stage):
    cases,_,t,_=source(stage)
    pilot=[]
    for key in (lambda z:z['layer']=='e' and z['observed'],lambda z:z['layer']=='p' and z['observed'],lambda z:z['q']=='2276'):
        pilot.append(next(x['idx'] for x in cases if key(t[x['idx']])))
    assert len(set(pilot))==3
    cases.sort(key=lambda v:pilot.index(v['idx']) if v['idx'] in pilot else 99)
    lines(out/'tasks.jsonl',cases)
    lines(out/'samples.jsonl',[dict(idx=x['idx'],q=x['q'],n=len(x['words']),cut=len(x['cuts']['at'])) for x in cases])
    h=dict(plan=sha(ROOT/PLAN),seen=stage,n=len(cases),panel=sha(out/'tasks.jsonl'),pilot=pilot,api=0,steps=0)
    write(out/'info.json',h);print(h)

def ship(out,panel,mode,gate='none'):
    from .ship import package
    h=read(use(panel,'info.json'))
    f=use(panel,'tasks.jsonl');assert h['plan']==sha(ROOT/PLAN) and h['panel']==sha(f)
    a=rows(f)
    assert mode in ('pilot','full')
    if mode=='pilot':a=a[:len(h['pilot'])]
    else:
        v=read(use(gate,'verified.json'))
        assert v['ok'] and v['mode']=='pilot' and v['panel']==panel
        for k,s in v['workers'].items():assert s==sha(out/'code'/k)
    spec=dict(scope='origin_width',mode=mode,panel=panel,planned_updates=0,teacher_mode='joint',proof=h['panel'],gate=gate)
    package(out,a,spec,['observed_gpu.py','tutor_steps.py'],'observed_gpu.py',1800)
def score(arr,p):
    m=math.fsum(arr[p])-math.fsum(arr[1-p])
    return dict(margin=m,prob=1/(1+math.exp(-m)),right=int(m>0))
def mismatch(a,b):
    return max(abs(u-v) for x,y in zip(a,b,strict=True) for u,v in zip(x,y,strict=True))

def verify(out,stage):
    spec,r,cfg,end=audit_gpu(stage);panel=spec['panel']
    assert spec['scope']=='origin_width' and end['unchanged'] and end['teacher']==spec['snapshot']==parent_check()
    assert cfg['trainable']==0 and not cfg['training'] and end['updates']==0
    h=read(use(panel,'info.json'));tasks=rows(use(panel,'tasks.jsonl'))
    assert h['plan']==sha(ROOT/PLAN) and h['panel']==spec['proof']==sha(use(panel,'tasks.jsonl'))
    full,drafts,prior,pairs=source(h['seen'])
    assert {x['idx']:x for x in tasks}=={x['idx']:x for x in full}
    rs=rows(ROOT/stage/'payload/tasks.jsonl')
    assert rs==tasks[:len(rs)] and len(rs)==(len(h['pilot']) if spec['mode']=='pilot' else 28)
    vv=rows(r/'positions.jsonl');summary=[];entries=[]
    assert len(vv)==end['n']==len(rs)*4 and end['paths']==18*len(rs)
    index={(u['idx'],u['arm']):u for u in vv}
    assert len(index)==len(vv)
    for j,x in enumerate(rs):
        i=x['idx'];v=prior[i];d=drafts[i];p=x['positive'];obs=v['observed'];step=v['split']
        k=len(x['cuts']['at']);n=len(x['answers'][0]);b=len(x['words'])
        ss={};probs={};errors=[];same=[]
        for arm in 'PNMS':
            z=index[i,arm];base=pairs[i,arm];c=x['prompts'][arm]
            assert z['q']==x['q']==base['q'] and z['split']==step and z['offset']==len(c['ids'])-1+k
            if arm in 'MN':
                if j==0:
                    shift=z['shift']
                    assert shift['shift_error']==0 and shift['start']==len(c['ids'])-1 and shift['negative']>1
                assert len(z['replay'])==b and all(math.isfinite(w) and w<=0 for w in z['replay'])
                if arm=='M':errors=[abs(u-y) for u,y in zip(z['replay'],d['teacher_logp'],strict=True)]
                assert obs==('lp' in z)
                if obs:
                    assert all(math.isclose(math.exp(u),y,rel_tol=3e-6,abs_tol=1e-10) for u,y in zip(z['lp'],z['prob'],strict=True))
                    probs[arm]=[z['prob'][p],z['prob'][1-p]]
                if k+n<=b:
                    for m,alt in enumerate(x['answers']):
                        for pos,valid in enumerate(covered(x['words'],k,alt)):
                            if not valid:break
                            if pos==step:same.append(abs(z['lp'][m]-z['padded'][m][pos]))
                            if alt[pos]==x['words'][k+pos]:
                                same.append(abs(z['padded'][m][pos]-z['replay'][k+pos]))
            raw=[u['lp'] for u in base['obs']]
            for seq in [raw,z['sentence'],z['padded']]:
                assert len(seq)==2 and all(len(u)==n for u in seq)
                assert all(math.isfinite(w) and w<=0 for u in seq for w in u)
            results=dict(paired=score(raw,p),sentence=score(z['sentence'],p),padded=score(z['padded'],p))
            ss[arm]=results
            entries.append(dict(idx=i,q=x['q'],layer=v['layer'],arm=arm,**results,
                 single=mismatch(raw,z['sentence']),width=mismatch(z['sentence'],z['padded']),
                 full_size=k+n<=b,first=category(results['paired']['margin'],results['sentence']['margin']),
                 last=category(results['sentence']['margin'],results['padded']['margin'])))
        change=None
        if obs:
            # Exact derivative of the difference in GT and foil logit coordinates, holding the student constant.
            change=((probs['M'][0]-probs['M'][1])-(probs['N'][0]-probs['N'][1]))*.5/(4*b)
            assert math.isfinite(change) and v['gradient_norm']>0
        summary.append(dict(idx=i,q=x['q'],cluster=v['cluster'],layer=v['layer'],original=v['selected'],observed=obs,step=d['step'],
               scores=ss,n=b,n_compared=len(same),max_causal=max(same,default=0.),max_actual=max(errors),probs=probs,
               exact_shift=change,approx_shift=v['counterfactual_logit'],kl_norm=v['gradient_norm'],short=(k+n>b)))
    lines(out/'samples.jsonl',summary);lines(out/'by_arm.jsonl',entries)
    q=dict(panel=panel,mode=spec['mode'],stage=stage,plan=h['plan'],n=len(summary),terms=sum(v['n'] for v in summary),
        actual=max(v['max_actual'] for v in summary),matched=sum(v['n_compared'] for v in summary),
        causal=max(v['max_causal'] for v in summary),teacher=spec['snapshot'],seconds=end['seconds'],
        workers={k:spec['files'][k] for k in ['observed_gpu.py','tutor_steps.py']},api=0,steps=0)
    print(q,flush=True)
    assert q['actual']==q['causal']==0
    if spec['mode']=='full':
        pre=read(use(spec['gate'],'verified.json'))
        assert pre['workers']==q['workers'] and pre['panel']==panel and pre['ok'] and pre['mode']=='pilot'
        _,r0,_,_=audit_gpu(pre['stage'])
        assert vv[:pre['n']*4]==rows(r0/'positions.jsonl')
        assert q['terms']==2921
    write(out/'verified.json',dict(q,ok=True))
def run(out,mode,*args):{'prepare':prepare,'ship':ship,'verify':verify,'report':report}[mode](out,*args)

def report(out,source):
    h=read(use(source,'verified.json'))
    assert h['ok'] and h['mode']=='full' and h['plan']==sha(ROOT/PLAN)
    rows0=rows(use(source,'samples.jsonl'));score0=rows(use(source,'by_arm.jsonl'))
    table={}
    for g in ('p','e','all'):
        ss=[t for t in rows0 if g=='all' or g==t['layer']]
        data=[t for t in score0 if g=='all' or g==t['layer']]
        ok=[t for t in ss if t['observed']]
        q=dict(n=len(ss),observed=len(ok),matched=Counter(t['original'] for t in ok),
           single_max=max(t['single'] for t in data),width_max=max(t['width'] for t in data),
           first=Counter(t['first'] for t in data),last=Counter(t['last'] for t in data),
           signs=Counter(category(t['approx_shift'],t['exact_shift']) for t in ok),
           positive=sum(t['exact_shift']>0 for t in ok))
        for method in ('paired','sentence','padded'):
            t=[dict(idx=t['idx'],cluster=t['cluster'],q=t['q'],**{a:t['scores'][a][method]['right'] for a in 'PNMS'},
                delta=t['scores']['M'][method]['prob']-t['scores']['N'][method]['prob']) for t in ss]
            q[method]=dict(accuracy=[sum(v[a] for v in t) for a in 'PNMS'],delta=paired(t,['delta']))
        table[g]=q
        print(g,q['observed'],q['signs'],q['first'],q['last'],[q[a]['accuracy'] for a in ('paired','sentence','padded')])
    lines(out/'samples.jsonl',rows0);write(out/'report.json',table)
    write(out/'info.json',dict(source=source,api=0,steps=0,plan=h['plan']))
