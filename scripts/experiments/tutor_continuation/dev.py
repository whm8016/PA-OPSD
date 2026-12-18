"""Use identical public inputs and batch composition for the fixed 62 dev students."""
from .plan import *
def prepare(o):
    o.mkdir()
    b=o.parent;pr=b.parent/'tutor_transfer_20261216_r1'
    assert read(b/'audit_static01/passed.json')['passed']
    m=read(b/'static01_in/manifest.json')
    src=pr/'score01/per_item.jsonl'
    ids=[r['i'] for r in rows(src) if r['panel']=='dev' and r['arm']=='parent']
    assert len(ids)==len(set(ids))==62
    dev={t['i']:t for t in rows(pr/'panel01/dev.jsonl')}
    for i in ids:add(o/'dev.jsonl',dev[i])
    models={'parent':m['parent'],'live':read(b/'cycle03/result/live_receipt.json')['sha']}
    for tag in m['arms']:models[tag]=read(b/'static01/result'/(tag+'_receipt.json'))['sha']
    write(o/'manifest.json',dict(stage=o.name.removesuffix('_in'),seed=1216,models=models,api=0,files={'dev.jsonl':digest(o/'dev.jsonl')},
        plan=m['plan'],parent=m['parent'],config=m['config'],source=digest(src),code={'worker.py':digest(S/'evaluate.py'),'loss.py':m['code']['loss.py']}))
    print(len(ids),len(set(models.values())),models['live']==models['replay'])
def audit(o,stage):
    o.mkdir()
    b=o.parent;d=b/stage;src=b/(stage+'_in')
    f=d/'result';m=read(src/'manifest.json')
    assert read(d/'returned.json')['sha']==digest(d/'return.tar') and read(d/'returned.json')['rc']=='0'
    cfg=read(f/'config.json');done=read(f/'done.json')
    assert cfg['input']==digest(src/'manifest.json') and cfg['stage']==stage and cfg['prefix']==cfg['lr']==0
    assert cfg['code'][0]==digest(d/'engine.py') and cfg['seed']==1216 and cfg['generation_batch']==16
    assert done['entry']==digest(d/'worker.py')==m['code']['worker.py'] and done['models']==m['models']
    for name,h in done['hashes'].items():assert digest(f/name)==h
    tok=Tokenizer.from_file(str(TOK));dev=rows(src/'dev.jsonl')
    assert len(dev)==62 and digest(src/'dev.jsonl')==m['files']['dev.jsonl']
    for tag,sha in m['models'].items():
        who=done['used'][tag]
        assert m['models'][who]==sha
        for t,r in zip(dev,rows(f/(who+'.jsonl')),strict=True):
            assert t['id']==r['id'] and t['prompt']==r['prompt'] and t['prediction']==r['prediction']
            assert tok.decode(r['tokens'])==r['content'] and len(r['tokens'])<=192
    write(o/'passed.json',dict(stage=stage,passed=True,n=len(dev),used=done['used'],api=0))
    print(done['used'])
if __name__=='__main__':
    if len(sys.argv)==2:prepare(Path(sys.argv[1]))
    else:audit(Path(sys.argv[1]),sys.argv[2])
