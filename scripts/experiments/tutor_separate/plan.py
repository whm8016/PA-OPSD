from .sample import *
def build(o,mode):
    o.mkdir();b=o.parent;pool=b/'sample01'
    check=read(pool/'receipt.json')
    for n,h in check['hashes'].items():assert digest(pool/n)==h
    assert check['program']==digest(S/'sample.py')
    xs=rows(pool/'pool.jsonl')
    screen=[x for x in xs if not x['strict']]
    blocked=exposed([e for x in screen for e in elements(x)])
    confirm=[x for x in xs if x['strict'] and not hits(elements(x)[0],blocked)]
    assert len(screen)==24 and len(confirm)==12 and [t['i'] for t in xs if t not in screen+confirm]==[278]
    assert len({x['id'].split('||')[0] for x in screen+confirm})==36
    for t in screen+confirm:
        facts(t);add(o/'panel.jsonl',t)
    ref=B/'probe01/result/parent.jsonl'
    assert digest(ref)==read(ref.parent/'done.json')['hashes'][ref.name]
    for t,x in zip(rows(pool/'reproduce.jsonl'),rows(ref)[:16],strict=True):
        assert t['prompt']==x['prompt'] and t['id']==x['id']
        add(o/'train.jsonl',t);add(o/'ref.jsonl',dict(id=t['id'],tokens=x['tokens']))
    stage=o.name.removesuffix('_in')
    assert mode in ('probe','trial') and stage.startswith(mode)
    manifest=dict(stage=stage,kind=mode,lr=0,seed=1216,api=0,parent=read(T/'capture02/result/config.json')['parent'],code={'worker.py':digest(S/'worker.py'),'loss.py':digest(S.parent/'tutor_inheritance/loss.py')},plan=digest(b/'预注册.md'),builder=digest(__file__),files={f.name:digest(f) for f in o.iterdir()})
    if mode=='trial':
        a=read(b/'audit_probe01/passed.json')
        assert a['passed'] and a['restored']==16
        last=read(b/'probe01_in/manifest.json')
        assert all(last[k]==manifest[k] for k in ('code','files','plan','builder','parent'))
    write(o/'manifest.json',manifest)
    print(stage,len(screen),len(confirm),manifest['parent'])
if __name__=='__main__':build(Path(sys.argv[1]),sys.argv[2])
