"""Replay per-position identities, raw prefix provenance, lengths and full denominators locally."""
from collections import Counter
import math,itertools
from .common import *
from .bank import contexts,bank
def run(out,stage):
    spec,r,cfg,done=audit_gpu(stage)
    assert spec['scope']=='teacher_replay' and done['unchanged'] and done['teacher']==spec['snapshot']==parent_check()
    assert cfg['trainable']==0 and not cfg['training'] and done['updates']==0 and spec['planned_updates']==0
    assert spec['conditions']==list('PNMS')
    mode=spec.get('teacher_mode','joint')
    assert mode==done.get('teacher_mode','joint') and done.get('disabled',0)==(196 if mode=='base' else 0)
    src=spec['origin'];f=use(src,'tasks.jsonl');info=read(use(src,'info.json'));raw=rows(use(info['bank'],'observations.jsonl'))
    assert sha(f)==spec['panel'] and len(raw)==72
    inputs=rows(ROOT/stage/'payload/tasks.jsonl')
    assert inputs==rows(f)[:len(inputs)]
    assert len(inputs)==(len(info['pilot']) if spec['mode']=='pilot' else len(raw))
    ctx,logs,filenames=contexts()
    assert filenames==read(use(info['bank'],'summary.json'))['sources']
    tasks={v['idx']:v for v in inputs};orig={x['idx']:x for x in raw};labels=bank()
    trace=read(r/'shift.json');assert trace and all(x['shift_error']==0 and x['wrong_by_one']>1 for x in trace)
    needed={(x['idx'],k,v) for x in inputs for k in x['cuts'] for v in 'PNMS'}
    res=[];count=0;per={}
    pulls=rows(r/'scores.jsonl')
    for rec in pulls:
        i,k,a=rec['idx'],rec['k'],rec['arm']
        item=orig[i];task=tasks[i];lab=labels[i];public=task['prompts']['P']
        assert (i,k,a) in needed;needed.remove((i,k,a))
        h,t,_=ctx[i]
        assert t['public']==public['messages'] and public['ids']==t['prompt']
        assert rec['q']==item['q']==task['q']==t['q']==lab['q']
        prefix=task['cuts'][k]
        assert prefix==t['tokens'][:len(prefix)]==item['prefixes'][k]['ids']
        assert not set(prefix)&{151643,151644,151645}
        if k!='empty':
            assert decode(prefix).strip()==h['t'][:h['ends'][lab[k]-1]].strip()
        view=task['prompts'][a]
        assert rec['offset']==len(prompt(view['messages']))+len(prefix)-1 and prompt(view['messages'])==view['ids']
        assert len({len(task['prompts'][x]['ids']) for x in 'NMS'})==1
        assert (lab['note'] in view['messages'][1]['content'])==(a=='M')
        assert task['donor']!=task['q']
        main=task['positive'];pair=rec['obs']
        pos,neg=pair[main],pair[1-main]
        ys=task['answers'];split=next(j for j,z in enumerate(zip(*ys,strict=False)) if z[0]!=z[1])
        assert rec['split']==split and rec['common']==0 and pos['lp'][:split]==neg['lp'][:split]
        for j,term in enumerate(pair):
            ans=ys[j];lp=term['lp'];count+=len(lp)
            assert len(ans)==len(lp)==len(term['argmax']) and all(math.isfinite(x) and x<=0 for x in lp)
            assert math.isclose(math.fsum(lp),term['total'],rel_tol=1e-10,abs_tol=1e-9)
            assert decode(ans)=='再核对一下，'+lab['valid' if j==main else 'invalid']
        margin=pos['total']-neg['total']
        pa=len(pos['lp']);pb=len(neg['lp'])
        s0=dict(idx=i,q=rec['q'],cluster=t['cluster'],u=t['u'],k=k,arm=a,strict=item['prefixes'][k]['strict'],
                terminal=item['prefixes'][k].get('terminal',False),family=lab['family'],edits=lab['edits'],len_good=pa,len_bad=pb,
                valid=pos['total'],invalid=neg['total'],margin=margin,prob=1/(1+math.exp(-margin)),
                token=pos['total']/pa-neg['total']/pb,first=pos['lp'][split]-neg['lp'][split],offset=rec['offset'])
        res.append(s0);per[(i,k,a)]=rec
    assert not needed and len(pulls)==done['n'] and count==done['terms']
    if spec['mode']=='full':
        prev=read(use(spec['pilot'],'verified.json'))
        _,d,_,_=audit_gpu(prev['source'])
        for z in rows(d/'scores.jsonl'):assert z==per[(z['idx'],z['k'],z['arm'])]
        assert count==info['positions']
    lines(out/'samples.jsonl',res)
    report=dict(ok=True,source=stage,worker=spec['files']['probe_gpu.py'],mode=spec['mode'],panel=spec['panel'],
        calls=len(pulls),teacher_mode=mode,terms=count,counts=Counter(x['k'] for x in res if x['arm']=='P'),steps=0,api=0,
        snapshot=spec['snapshot'],unchanged=done['unchanged'],peak=done['peak'],seconds=done['seconds'],
        shift_max=max(x['shift_error'] for x in trace),negative_min=min(x['wrong_by_one'] for x in trace))
    write(out/'verified.json',report)
    print(report)
