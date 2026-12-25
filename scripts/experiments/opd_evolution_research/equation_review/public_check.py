"""Audit a public readout on CPU. Same public sequences, hashes, and population before scoring."""
from .common import *
from . import public
from .ship import verify
from .check import measure
from .update_check import head
from .sensitivity import strict
from .independent import audit
from tokenizers import Tokenizer

def run(out,folder,smoke=''):
    p,r,s,d=verify(folder)
    assert s['display']==sha(ROOT/public.PLAN) and s['training']==sha(ROOT/'训练约定.md')
    gen=rows(r/'samples.jsonl')
    tasks=rows(p/'tasks.jsonl')
    assert tasks==public.data()[:s['n']]
    models,paths,seed=public.bundle(s['checks'])
    assert s['trial']==seed and models==s['models']
    assert d['hashes']==dict(base=s['base'],**models)
    assert all(sha(f)==sha(p/k) for k,f in paths.items())
    arms=['base',*models]
    assert d['n']==len(tasks) and len(gen)==len(arms)*len(tasks) and d['steps']==0
    tbl={x['q']:x for x in rows(use('roles02','samples.jsonl'))}
    alt={x['i']:x for x in rows(use('roles_shift01','samples.jsonl'))}
    idx={x['i']:x for x in rows(use('panel01','ext.jsonl'))}
    tok=Tokenizer.from_file(str(TOK))
    records=[];pairs=[]
    for j,t in enumerate(tasks):
        i=t['i'];q=t['q'];h=idx[i];v=tbl[q]
        if t['role_id']:
            z=alt[i]
            v=dict(v,base=z['base'],role=z['role'],reference=z['ref'])
        assert v['role'] in t['msg'][-1]['content'] and v['body'] in t['msg'][-1]['content']
        case=dict(i=i,q=q,u=h['u'],seed=s['trial'],source=h['source'],partition=h['partition'],
            repeat=h['repeat'],cluster=t['cluster'],role_id=t['role_id'],group=v['group'],truth=v['base'],
            role=v['role'],reference=v['reference'],body=v['body'])
        base=gen[j]
        for a,arm in enumerate(arms):
            x=gen[a*len(tasks)+j]
            assert (x['arm'],x['i'],x['q'],x['role_id'],x['batch'])==(arm,i,q,t['role_id'],j//s['batch'])
            assert x['shared_head']==head(dict(t,draft=base['tokens']['draft']))
            assert x['own_head']==head(dict(t,draft=x['tokens']['draft']))
            if not a:assert x['tokens']['shared']==x['tokens']['own']
            scores={}
            for kind in ('draft','shared','own'):
                candidate=dict(tokens=x['tokens'][kind],text=x['text'][kind])
                assert candidate['tokens'][-1]==151645 or len(candidate['tokens'])==36
                value=measure(candidate,tok,v['base'])
                if value['parsed']:assert audit(value,v['base'])==1
                value['strict']=bool(strict(case,value) and not value['extra'] and not value['cap'])
                scores[kind]=value
            records.append(dict(**case,arm=arm,**scores))
        pairs.append(dict(i=i,q=q,role_id=t['role_id'],draft=base['tokens']['draft'],review=base['tokens']['shared']))
    if s['mode']=='public_read':
        gate=read(use(smoke,'verified.json'))
        assert len(tasks)==157 and gate['mode']=='public_smoke' and gate['n']==8
        assert gate['code']==s['code'] and gate['arms']==list(models)
        assert pairs[:8]==rows(use(smoke,'base.jsonl'))
        if seed==gate['seed']:assert records[:8*len(arms)]==rows(use(smoke,'samples.jsonl'))
    else:assert s['mode']=='public_smoke' and len(tasks)==8
    lines(out/'samples.jsonl',records)
    lines(out/'base.jsonl',pairs)
    receipt=dict(passed=True,mode=s['mode'],code=s['code'],folder=folder,seed=seed,n=len(tasks),
                    cases=len(records),arms=list(models),models=models,peak=d['peak'],steps=0,api=0)
    write(out/'verified.json',receipt)
    print(receipt['mode'],len(tasks),receipt['arms'],len(records),d['peak'])
