from .bank import *
from ..tutor_contrast.plan import PRE,elements,hits,exposed
S=Path(__file__).parent
def run(o,kind):
    assert kind in ('probe','short')
    o.mkdir();b=o.parent
    stage=o.name.removesuffix('_in')
    assert stage.startswith(kind)
    if kind=='short':
        gate=read(b/'audit_probe01/passed.json')
        assert gate['crossed'] and gate['restored']==32 and gate['plan']==digest(b/'方案.md')
    v=read(b/'evidence01/fork.json')
    assert v['entry']==digest(S/'evidence.py') and v['hashes']==digest(B/'drop01/result/done.json')
    assert v['source']==digest(B/'drop01_in/manifest.json')
    assert digest(B/'drop01_in/train.jsonl')==read(B/'drop01_in/manifest.json')['files']['train.jsonl']
    people=rows(B/'drop01_in/train.jsonl')[:16]
    assert people[13]['i']==263
    d={t['i']:t for t in rows(PRE/'panel01/train.jsonl')}
    dev=rows(PRE/'panel01/dev.jsonl')
    task=v['task'];fork=v['fork']
    extra=[d[i] for i in [13,301,316,60,61,303]]
    extra_block=exposed(elements(d[263]))
    dev_block=exposed([elements(t)[0] for t in dev])
    for t in people+extra:
        facts(t)
        assert t['id']==d[t['i']]['id'] and t['prompt']==d[t['i']]['prompt']
        assert not hits(elements(t)[0],dev_block)
        if t in extra:assert not any(hits(x,extra_block) for x in elements(t))
        add(o/('extra.jsonl' if t in extra else 'train.jsonl'),t)
    refs={}
    for name in ['full','omit149']:
        f=B/'drop01/result'/(name+'.jsonl')
        assert digest(f)==read(f.parent/'done.json')['hashes'][f.name]
        rs=rows(f)[:16]
        for t,r in zip(people,rs,strict=True):
            assert r['id']==t['id'] and r['prompt']==t['prompt']
            add(o/(name+'_ref.jsonl'),r)
        refs[name]=rs[13]['tokens']
    p=commonprefix(list(refs.values()))
    assert p==fork['prefix'] and len(p)==64 and refs['full'][64]==fork['l'] and refs['omit149'][64]==fork['r']
    eq=refs['full'][64:70]
    assert Tokenizer.from_file(str(TOK)).decode(eq)==' × 2 + 6'
    write(o/'choice.json',dict(i=263,prefix=p,positive=eq[0],negative=refs['omit149'][64],equation=eq,old_prefix=task['prefix'],old=task['step']))
    model={k:read(B/f'weights02/{k}_receipt.json')['sha'] for k in refs}
    cfg={digest(B/f'weights02/{k}/adapter_config.json') for k in refs};assert len(cfg)==1
    m=dict(stage=stage,kind=kind,lr=0 if kind=='probe' else 1e-5,parent=model['omit149'],models=model,config=cfg.pop(),seed=1216,api=0,plan=digest(b/'方案.md'),builder=digest(__file__),code={'worker.py':digest(S/'worker.py'),'loss.py':digest(S.parent/'tutor_inheritance/loss.py')},files={f.name:digest(f) for f in o.iterdir()})
    if kind=='short':
        prev=read(b/'probe01_in/manifest.json')
        assert all(prev[k]==m[k] for k in ('files','config','models','builder','code','plan'))
    write(o/'manifest.json',m)
    print(stage,m['parent'],len(p),eq)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
