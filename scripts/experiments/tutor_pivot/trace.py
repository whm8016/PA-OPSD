"""Recover the actual teacher-forcing histories without a decode/encode round trip."""
from .prepare import *
ARMS=['live','fixed','once','perm']
def versions():
    weights={}
    for j in (1,2,3):
        assert read(A/f'audit_cycle0{j}/ok.json')['passed']
        for arm in ARMS:
            if j==1 and arm=='fixed':continue
            receipt=read(A/f'cycle0{j}/result/{arm}_receipt.json')
            loc=A/f'weights/pull0{j}/{arm}/adapter_model.safetensors'
            assert digest(loc)==receipt['sha'] and receipt['count']==12*j
            weights[arm+str(j)]=dict(path=f'../../{A.name}/cycle0{j}/result/{arm}',sha=receipt['sha'])
    return weights

def locate(b):
    tok=Tokenizer.from_file(str(TOK));src,ts=cohort()
    qs=rows(b/'fit01/result/pooled.jsonl')
    assert digest(b/'fit01/result/pooled.jsonl')==read(b/'fit01/result/done.json')['sha']['pooled.jsonl']
    result=[]
    for t,x in zip(ts,qs,strict=True):
        assert t['id']==x['id'] and t['prompt']==x['prompt']
        n=x['event']['index']
        assert x['tokens'][:n]==x['event']['prefix']
        for name,j,word in [('opening',n,'在'),('follow',n+6,'你')]:
            if name=='follow' and tok.decode(x['tokens'][n:j])!='在那道题里，':continue
            assert tok.decode(x['tokens'][j:j+1])==word
            result.append(dict(i=t['i'],q=facts(t)[0],name=name,prefix=x['tokens'][:j],token=x['tokens'][j]))
    assert len(result)==60
    return result

def make(o):
    b=o.parent;src,ts=cohort()
    assert read(b/'audit_fit01/passed.json')['passed']
    indices=locate(b);weights=versions()
    o.mkdir()
    for t in ts:add(o/'pool.jsonl',t)
    for t in indices:add(o/'indices.jsonl',t)
    for t,x,y in zip(src[:12],rows(A/'read01/result/parent_F.jsonl')[:12],rows(A/'cycle02/result/live_F.jsonl')[:12],strict=True):
        assert x['prompt']==y['prompt']==t['prompt']
        add(o/'replay.jsonl',dict(**t,parent=x['tokens'],live2=y['tokens']))
    write(o/'manifest.json',dict(files={x.name:digest(x) for x in o.iterdir()},parent=digest(START),seed=1216,
        stage=o.name.removesuffix('_in'),api=0,lr=0,steps=0,versions=weights,batch=12,limit=192,
        code={'worker.py':digest(HERE/'trace_worker.py'),'prepare.py':digest(HERE/'prepare.py')},plan=digest(b/'位置复核.md')))
    print(len(weights),len(indices),len(ts))
if __name__=='__main__':make(Path(sys.argv[1]))
