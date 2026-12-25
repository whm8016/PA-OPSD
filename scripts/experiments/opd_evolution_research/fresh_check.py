"""Replay full drafts from the actual sampled tokens. Report mathematical preference only."""
from .common import *
from .score import paired,contrast,STATS,estimates
from collections import defaultdict,Counter
import math
def run(out,trial):
    spec,r,cfg,done=audit_gpu(trial)
    assert done['teacher']==spec['snapshot']==parent_check() and done['unchanged'] and not cfg['training']
    src=spec['origin'];info=read(use(src,'info.json'))
    assert info['teacher_mode']==spec['teacher_mode']==done['teacher_mode']
    assert done['disabled']==196*int(spec['teacher_mode']=='base')
    assert info['runs']==spec['conditions']==list('PNM')
    assert not done['updates'] and not cfg['trainable']
    trace=read(r/'shift.json')
    assert trace and all(t['shift_error']==0 and t['wrong_by_one']>1 for t in trace)
    data=rows(ROOT/trial/'payload/tasks.jsonl')
    assert data==rows(use(src,'tasks.jsonl'))[:len(data)] and spec['panel']==sha(use(src,'tasks.jsonl'))
    assert len(data)==(len(info['pilot']) if spec['mode']=='pilot' else 32)
    orig=read(use(info['source'],'verified.json'))
    _,raw,_,_=audit_gpu(orig['stage'])
    drafts={v['idx']:v for v in rows(raw/'rollouts.jsonl') if v['arm']=='live'}
    refs={x['idx']:x for x in rows(use(info['facts'],'samples.jsonl'))}
    texts={x['idx']:x for x in rows(use(info['bank'],'observations.jsonl'))}
    panel={x['idx']:x for x in rows(use(info['panel'],'tasks.jsonl'))}
    controls={x['idx']:x for x in rows(use(info['old'],'tasks.jsonl'))}
    assert sorted(drafts)==sorted(refs)==sorted(panel)
    req={(v['idx'],k,a):v for v in data for k in v['cuts'] for a in info['runs']}
    counted=0;logs={};measures=[];groups=defaultdict(dict)
    for z in rows(r/'scores.jsonl'):
        i,k,a=key=z['idx'],z['k'],z['arm'];v=req.pop(key)
        h=drafts[i];x=refs[i];obs=texts[i];m=obs['annotation'];m0=v['positive']
        assert v['prompts']==panel[i]['prompts'] and v['answers']==controls[i]['answers'] and m0==controls[i]['positive']
        assert v['prompts']['P']['ids']==h['prompt'] and v['prompts']['M']['ids']==h['teacher']
        assert len(h['teacher'])==len(v['prompts']['N']['ids'])
        pg=v['prompts'][a]
        assert prompt(pg['messages'])==pg['ids'] and z['common']==0
        prefix=v['cuts'][k]
        assert v['q']==h['q']==z['q']==x['q']
        assert z['offset']==len(pg['ids'])+len(prefix)-1
        if k!='empty':
            assert k==('e' if x['error'] else 'p' if x['correct'] else 'u')
            assert prefix==(h['tokens'][:-1] if h['ended'] else h['tokens']) and decode(prefix)==x['text']
        else:assert not prefix
        pos,neg=[z['obs'][j] for j in (m0,1-m0)]
        fork=next(j for j,(u,b) in enumerate(zip(*v['answers'])) if u!=b)
        assert fork==z['split'] and pos['lp'][:fork]==neg['lp'][:fork]
        for j,t in enumerate(z['obs']):
            assert decode(v['answers'][j])=='再核对一下，'+m['valid' if j==m0 else 'invalid']
            assert len(t['lp'])==len(v['answers'][j]) and all(math.isfinite(p) and p<=0 for p in t['lp'])
            assert math.isclose(math.fsum(t['lp']),t['total'],abs_tol=1.e-8)
            counted+=len(t['lp'])
        margin=pos['total']-neg['total'];lp=len(pos['lp']);ln=len(neg['lp'])
        b=dict(idx=i,u=h['u'],q=x['q'],cluster=x['cluster'],k=k,arm=a,strict=k in 'pe' and h['ended'],terminal=h['ended'],
            family=m['family'],edits=m['edits'],len_good=lp,len_bad=ln,valid=pos['total'],invalid=neg['total'],margin=margin,
            prob=1/(1+math.exp(-margin)),token=pos['total']/lp-neg['total']/ln,first=pos['lp'][fork]-neg['lp'][fork])
        measures.append(b);groups[i,k][a]=b;logs[key]=z
    assert not req and counted==done['terms'] and len(logs)==done['n']
    if spec['mode']=='full':
        assert counted==info['positions']
        prev=read(use(spec['pilot'],'verified.json'))
        _,q,_,_=audit_gpu(prev['source'])
        for z in rows(q/'scores.jsonl'):assert logs[z['idx'],z['k'],z['arm']]==z
    res={}
    for kind in ['p','e','u','empty','all','finished']:
        subset=[g for (i,k),g in groups.items() if k==kind or (kind=='all' and k!='empty') or (kind=='finished' and k!='empty' and g['P']['terminal'])]
        if not subset:continue
        entry={}
        for tag in ['MP','MN','NP']:
            values=[contrast(g,*tag) for g in subset]
            ss=paired(values,STATS)
            for k in ('flip','chg_first','chg_norm'):ss[k]=dict(Counter(x[k] for x in values))
            entry[tag]=ss
        for a in 'PNM':
            est=[estimates(g[a]) for g in subset]
            entry[a]={k:sum(v[k] for v in est) for k in ('right','wrong','tie','norm_right')}
        res[kind]=entry
        print(kind,entry['MP']['rows'],entry['MP']['flip'],round(entry['MP']['mean']['margin'],4))
    write(out/'report.json',res);lines(out/'samples.jsonl',measures)
    write(out/'verified.json',dict(ok=True,source=trial,worker=spec['files']['probe_gpu.py'],mode=spec['mode'],panel=spec['panel'],
                 teacher_mode=spec['teacher_mode'],calls=len(logs),terms=counted,updates=0,api=0))
