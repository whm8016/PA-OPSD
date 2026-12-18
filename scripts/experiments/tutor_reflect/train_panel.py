"""Build a privileged panel only for workflows passing the registered checks and raw review."""
from .propose import *
from . import locked
def allowed(b):
    manual=read(b/'admission.json')
    assert manual['stage'] in ('03','06')
    d=b/('report'+manual['stage'])
    result=read(d/'summary.json')
    assert result['sha']==digest(d/'full.jsonl')
    assert manual['ratings']==result['sha'] and manual['review']==digest(b/'原文核对.md')
    proposed=[k for k in ('generic','skill') if result['gates'][k+'-plain']['candidate']]
    assert set(manual['runs'])<=set(proposed)
    assert len(manual['runs'])==len(set(manual['runs']))>0
    return manual['runs']
def jobs_for_training(b):
    arms=allowed(b)
    maker=locked.make if read(b/'admission.json')['stage']=='06' else make_jobs
    return [x for x in maker(b,'fit') if x['arm'] in arms]
def advise(o):
    second=read(o.parent/'admission.json')['stage']=='06'
    batch(o,jobs_for_training(o.parent),locked.verify_parts if second else validate,budget=3600 if second else 2700,workers=4)
def records(b):
    d=b/'train_advice01';gs=data(b)
    assert read(d/'done.json')['sha']==digest(d/'answers.jsonl')
    assert rows(d/'jobs.jsonl')==jobs_for_training(b)
    ans={x['k']:x for x in rows(d/'answers.jsonl')};tok=Tokenizer.from_file(str(TOK))
    arms=allowed(b);plan={}
    if read(b/'admission.json')['stage']=='06':
        proposals=locked.inputs(b,'fit',d.name,arms)
        result=[]
        for j,t in enumerate(gs['fit']):
            assert t==encode(t,'',tok)
            ys={k:proposals[k][j] for k in arms}
            for v in ys.values():
                assert v['id']==t['id'] and v['public'][:2]==t['public']
                assert v['prompt'][:len(t['prompt'])]==t['prompt'] and len(t['prompt'])<len(v['prompt'])<=4096-192
            result.append(dict(t,private={k:v['prompt'] for k,v in ys.items()},teacher={k:v['public'] for k,v in ys.items()}))
        return result
    for x in rows(d/'jobs.jsonl'):
        v=ans[x['k']];msg=json.loads(x['messages'][1]['content'])
        if v['ok']:
            assert json.loads(read(d/'records'/v['source'])['content'])==v['value']
            validate(v['value'],x)
        plan[x['i'],x['arm']]=v['value']['response'] if v['ok'] else msg['草稿']
    result=[]
    for t in gs['fit']:
        assert t==encode(t,'',tok)
        ys={k:teacher(t,plan[t['i'],k],tok) for k in arms}
        assert all(len(v['prompt'])+160<=4096 and v['public'][1:]==t['public'][1:] for v in ys.values())
        result.append(dict(t,private={k:v['prompt'] for k,v in ys.items()},teacher={k:v['public'] for k,v in ys.items()}))
    return result
def prepare(o,kind):
    b=o.parent;ts=records(b);arms=allowed(b)
    if kind=='short':
        ts=ts[:2];check=data(b)['gate'][:4]
    else:
        assert kind=='full' and read(b/'audit_fit04/passed.json')['passed']
        assert read(b/'fit04_in/manifest.json')['code']==dict(**{'worker.py':digest(HERE/'learn.py'),'objective.py':digest(HERE/'objective.py')})
        check=data(b)['reserve']
    assert not {t['i'] for t in check}&{t['i'] for t in ts}
    o.mkdir()
    for t in ts:add(o/'train.jsonl',t)
    for t in check:add(o/'check.jsonl',t)
    write(o/'manifest.json',dict(files={x.name:digest(x) for x in o.iterdir()},code={'worker.py':digest(HERE/'learn.py'),'objective.py':digest(HERE/'objective.py')},
        plan=digest(b/'训练计划.md'),parent=digest(START),seed=1216,lr=1e-5,api=0,steps=len(ts)//2,arms=arms,kind=kind,
        stage=o.name.removesuffix('_in'),admission=digest(b/'admission.json'),reviews=digest(b/'train_advice01/answers.jsonl')))
if __name__=='__main__':
    if sys.argv[1]=='hidden' or len(sys.argv)==2:main(advise)
    else:prepare(Path(sys.argv[1]),sys.argv[2])
