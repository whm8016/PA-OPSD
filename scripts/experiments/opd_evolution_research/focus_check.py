"""Audit paired explanations in both orders, reunite by unmodified source draft."""
from .common import *
from .focus import choices,readbank,PLAN
from .score import category,paired
from collections import Counter,defaultdict
import math
def run(out,stage):
    spec,back,cfg,done=audit_gpu(stage)
    assert done['teacher']==spec['snapshot']==parent_check() and done['unchanged']
    assert cfg['trainable']==done['updates']==0 and not cfg['training']
    mode=spec['teacher_mode']
    assert done['teacher_mode']==mode and done['disabled']==196*int(mode=='base')
    trace=read(back/'shift.json')
    assert len(trace)==2 and all(t['shift_error']==0 and t['wrong_by_one']>1 for t in trace)
    origin=spec['origin'];cfg0=read(use(origin,'info.json'))
    assert cfg0['plan']==sha(ROOT/PLAN) and cfg0['teacher_mode']==mode
    ref=readbank(use(origin,'statements.psv'))
    assert sha(use(origin,'statements.psv'))==cfg0['clauses']
    old={v['idx']:v for v in rows(use(cfg0['origin'],'tasks.jsonl'))}
    meta={v['idx']:v for v in rows(use(origin,'samples.jsonl'))}
    payload=rows(ROOT/stage/'payload/tasks.jsonl')
    assert spec['conditions']==list('PNMS')
    assert spec['panel']==sha(use(origin,'tasks.jsonl')) and payload==rows(use(origin,'tasks.jsonl'))[:len(payload)]
    assert len(payload)==(len(cfg0['pilot']) if spec['mode']=='pilot' else 56)
    expected={(x['idx'],a):x for x in payload for a in spec['conditions']}
    log={};scores=[];by=defaultdict(dict);count=0
    for z in rows(back/'scores.jsonl'):
        j=z['idx'];i,h=divmod(j,2);a=z['arm'];k=z['k'];info=meta[j]
        x=expected.pop((j,a));u=old[i];r=ref[x['q']]
        assert x['q']==z['q']==u['q']==info['q'] and x['u']==u['u']
        assert info['real']==i and k==info['k'] and h==info['kind'] and k in ('p','e')
        assert x['cuts']=={k:u['cuts'][k]} and decode(x['cuts'][k])==info['draft_text']
        assert all(x['prompts'][v]==u['prompts'][v] for v in 'PNM')
        p=x['prompts'][a]
        assert prompt(p['messages'])==p['ids']
        assert z['offset']==len(p['ids'])+len(x['cuts'][k])-1
        assert z['common']==0 and len({len(x['prompts'][v]['ids']) for v in 'NMS'})==1
        if a=='S':assert r['note'] in p['messages'][1]['content']
        yy,t=choices(r,h)
        assert yy==x['answers'] and t==x['positive']
        for ans,g in zip(yy,z['obs'],strict=True):
            assert len(g['lp'])==len(ans) and all(math.isfinite(m) and m<=0 for m in g['lp'])
            assert math.isclose(math.fsum(g['lp']),g['total'],abs_tol=1e-8)
            count+=len(ans)
        y,n=z['obs'][t],z['obs'][1-t];f=z['split']
        assert f==next(m for m,(l,b) in enumerate(zip(*yy)) if l!=b)
        assert y['lp'][:f]==n['lp'][:f]
        gap=y['total']-n['total']
        v=dict(idx=i,h=h,arm=a,q=x['q'],k=k,cluster=info['cluster'],valid=y['total'],invalid=n['total'],
            margin=gap,first=y['lp'][f]-n['lp'][f],prob=1/(1+math.exp(-gap)),length=len(yy[0]),
            accept=decode(yy[t]),reject=decode(yy[1-t]))
        scores.append(v);log[(j,a)]=z
        by[(i,a)][h]=v
    assert not expected and done['n']==len(log)==len(scores) and count==done['terms']
    if spec['mode']=='full':
        gate=read(use(spec['pilot'],'verified.json'));assert gate['teacher_mode']==mode
        assert count==cfg0['positions']
        _,rp,_,_=audit_gpu(gate['source'])
        for z in rows(rp/'scores.jsonl'):assert log[z['idx'],z['arm']]==z
    keys=('right','wrong','tie','both','unstable','margin','prob','valid','invalid','first')
    pairs=defaultdict(dict);combined=[]
    for (i,a),v in by.items():
        assert sorted(v)==[0,1]
        f={k:(v[0][k]+v[1][k])*.5 for k in ('margin','prob','valid','invalid','first')}
        sign=category(v[0]['margin'],v[1]['margin'])
        obj=dict(idx=i,q=v[0]['q'],cluster=v[0]['cluster'],k=v[0]['k'],arm=a,order=sign,**f,
                 right=int(f['margin']>0),wrong=int(f['margin']<0),tie=int(not f['margin']),
                 both=int(sign=='rr'),unstable=int(sign not in ('rr','ww')))
        pairs[i][a]=obj;combined.append(obj)
    detail=[];report={}
    for key0 in ('p','e','all'):
        seq=[v for v in pairs.values() if key0=='all' or v['P']['k']==key0]
        assert seq
        extra={}
        for a in 'PNMS':
            extra[a]={k:sum(x[a][k] for x in seq) for k in keys[:5]}|dict(n=len(seq),prob=sum(x[a]['prob'] for x in seq)/len(seq))
        for cmp in ('MP','MN','SM','SN','SP','NP'):
            records=[]
            for g in seq:
                l,r=map(g.get,cmp)
                row=dict(idx=l['idx'],q=l['q'],cluster=l['cluster'],k=l['k'],contrast=cmp,
                    flip=category(r['margin'],l['margin']),before=r['margin'],after=l['margin'],
                    **{m:l[m]-r[m] for m in keys})
                records.append(row)
            extra[cmp]=paired(records,keys)|{'flip':dict(Counter(x['flip'] for x in records))}
            if key0=='all':detail+=records
        print(key0, [(a,extra[a]['right'],extra[a]['both']) for a in 'PNMS'],extra['MP']['flip'],extra['SM']['flip'])
        report[key0]=extra
    lines(out/'scores.jsonl',scores);lines(out/'samples.jsonl',combined);lines(out/'differences.jsonl',detail)
    write(out/'report.json',report)
    write(out/'verified.json',dict(ok=True,source=stage,worker=spec['files']['probe_gpu.py'],
        panel=spec['panel'],teacher_mode=mode,mode=spec['mode'],n=len(scores),terms=count,api=0,updates=0))
