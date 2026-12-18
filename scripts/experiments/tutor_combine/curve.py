"""Ordinary deployment trajectories. Pinned Content is run separately through tutor_admit.official."""
from .pack import *
from ..tutor_admit.official import PIN,BUNDLE,upstream,verify_output,hashlib,DIMS
from ..tutor_admit.analysis import paired,load_scores
ROUTES=['live1','live2','fixed2']
PRIOR=['content_parent01','content_final01','content_curve01']
def reference():
    dev=PRE/'panel01/dev.jsonl'
    assert digest(dev)==read(PRE/'panel01/manifest.json')['files']['dev.jsonl']
    ts=rows(dev);assert len(ts)==140
    expected={};versions={}
    for name in ROUTES:
        k=name[:-1];r=int(name[-1]);stage=f'cycle{r:02}'
        z=read(A/('audit_'+stage)/'ok.json')
        src=A/(stage+'_in')/'manifest.json'
        assert z['inputs']==digest(src) and z['passed'] and read(src)['files']['dev.jsonl']==digest(dev)
        result=A/stage/'result'
        hashes=read(result/'done.json')['hashes']
        for f in [k+'_receipt.json',k+'_dev.jsonl','config.json']:assert hashes[f]==digest(result/f)
        receipt=read(result/(k+'_receipt.json'))
        assert receipt['sha']==z['receipts'][k]['sha'] and receipt['count']==12*r
        versions[name]=receipt['sha']
        xs=rows(result/(k+'_dev.jsonl'))
        assert len(xs)==16 and [v['id'] for v in xs]==[t['id'] for t in ts[:16]]
        expected[name]=[v['tokens'] for v in xs]
    return dev,versions,expected
def prepare(o):
    dev,versions,expected=reference();o.mkdir()
    shutil.copyfile(dev,o/'dev.jsonl');write(o/'expected.json',expected)
    m=dict(stage=o.name.removesuffix('_in'),seed=1216,parent=digest(PRE/'weights01/live3/adapter_model.safetensors'),
        plan=digest(o.parent/'跨代复核.md'),trajectory=True,versions=versions,batch=16,limit=192,steps=0,api=0,
        files={f.name:digest(f) for f in o.iterdir()},code={'worker.py':digest(HERE/'trajectory.py')})
    write(o/'manifest.json',m);print(m['versions'])
def audit(o,stage):
    b=o.parent;src=b/(stage+'_in');base=b/stage;d=base/'result'
    dev,versions,expected=reference();ts=rows(dev)
    assert read(base/'returned.json')==dict(rc='0',sha=digest(base/'return.tar'))
    m=read(src/'manifest.json');done=read(d/'done.json');c=read(d/'config.json')
    assert c['stage']==stage==m['stage'] and c['input']==digest(src/'manifest.json')
    assert done['versions']==versions==m['versions'] and done['entry']==digest(HERE/'trajectory.py')==digest(base/'worker.py')
    assert c['plan']==digest(b/'跨代复核.md')==m['plan'] and c['seed']==1216 and done['penalty']==1.05
    assert done['steps']==done['api']==c['lr']==0 and done['batch']==16 and done['limit']==192
    for name in ['cycle01','cycle02']:
        prior=read(A/name/'result/config.json')
        for f in ['base','parent','seed','device','torch','tf','peft','bf16','generation_batch','dev','code']:assert c[f]==prior[f]
    for folder,manifest in [(src,m['files']),(d,done['sha'])]:
        for f,h in manifest.items():assert digest(folder/f)==h
    assert digest(dev)==digest(src/'dev.jsonl') and expected==read(src/'expected.json')
    g,h,gold=upstream()
    assert set(x['id'] for x in ts)==set(gold)
    tok=Tokenizer.from_file(str(TOK));bank={};links=[];paths=[]
    for name in ROUTES:
        f=d/(name+'.jsonl');paths.append(f)
        ys=rows(f);assert [v['tokens'] for v in ys[:16]]==expected[name]
        for t,v in zip(ts,ys,strict=True):
            verify_output(t,v,tok,192)
            key=hashlib.sha256((t['id']+'|'+v['content']).encode()).hexdigest()
            bank[key]=dict(key=key,id=t['id'],text=v['content'])
            links.append(dict(key=key,id=t['id'],name=name,q=facts(t)[0],i=t['i'],n=len(v['tokens'])))
    old={}
    for tag in PRIOR:
        v=read(A/tag/'config.json')
        assert v['upstream']==PIN and v['scorer']==digest(g.__file__) and v['gold']==digest(BUNDLE/'gold.jsonl')
        assert read(A/tag/'done.json')['sha']==digest(A/tag/'scores.jsonl')
        for y in rows(A/tag/'scores.jsonl'):
            if y['ok']:old.setdefault(y['key'],[]).append(y['content_scores'])
    conflicts=[k for k,v in old.items() if any(x!=v[0] for x in v)]
    o.mkdir();xs=list(bank.values());random.Random(121712).shuffle(xs)
    for x in xs:add(o/'bank.jsonl',x)
    for x in links:add(o/'links.jsonl',x)
    m=dict(stage=stage,upstream=PIN,scorer=digest(g.__file__),gold=digest(BUNDLE/'gold.jsonl'),bank=digest(o/'bank.jsonl'),
           links=digest(o/'links.jsonl'),n=len(links),unique=len(xs),inputs={str(f):digest(f) for f in paths})
    write(o/'verified.json',m)
    stats=dict(passed=True,matches=48,empty=sum(not x['text'].strip() for x in xs),prior_conflicts=conflicts,
        related_conflicts=sorted(set(conflicts)&set(bank)),unique=len(bank),new=len(set(bank)-set(old)))
    write(o/'passed.json',stats);print(stats)
if __name__=='__main__':{'prepare':prepare,'audit':audit}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
