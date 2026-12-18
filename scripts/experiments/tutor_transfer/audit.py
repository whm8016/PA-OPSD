"""Reconcile the model, input, labels, gradient and free output of each transfer run."""
from .lessons import *
from collections import Counter
def audit(out,stage):
    out.mkdir()
    root=out.parent
    f=check(root/stage)
    p=root/(stage+'_in')
    cfg=read(f/'config.json');m=read(p/'manifest.json')
    assert cfg['input']==digest(p/'manifest.json') and cfg['lr']==m['lr']==1e-5
    assert cfg['generation_batch']==16 and cfg['prefix']==0 and cfg['seed']==1216
    assert cfg['code'][0]==digest(f.parent/'engine.py')
    data=rows(p/'train.jsonl');dev=rows(p/'dev.jsonl')
    by={r['i']:r for r in data}
    tok=Tokenizer.from_file(str(TOK))
    tr={t['id']:t for t in data+dev}
    assert len(tr)==len(data)+len(dev)
    checks={}
    for name in m['arms']:
        steps=[r for r in rows(f/'steps.jsonl') if r['tag']==name]
        batches=read(p/(name+'.json'))
        rec=read(f/(name+'_receipt.json'))
        assert rec['delta']>0 and rec['frozen'] and rec['loaded']+len(steps)==rec['count']
        assert rec['loaded']==m.get('steps',0)
        assert steps[0]['shift']<2.5
        for xs,s in zip(batches,steps,strict=True):
            assert s['norm']>0 and s['error']<2e-6 and s['lr']==m['lr']
            assert s['people']==[x['i'] for x in xs] and len(xs)<=4
            for x,y,g in zip(xs,s['labels'],s['grad'],strict=True):
                a=by[x['i']];d=by[x['donor']]
                assert a['current']==d['current'] and a['id']!=d['id']
                assert a['role']!='confirm' and d['role']!='confirm'
                assert x['prompt']==a['prompt'] and [v for v in y if v!=-100]==x['step']
                assert tok.decode(x['prefix'],skip_special_tokens=False)==truth(a,x['sentence'])==x['sentence']
                assert tok.decode(x['step'],skip_special_tokens=False)==x['hint']
                assert all(v==0 for v,t in zip(g,y) if t==-100) and max(g)>0
        checks[name]=dict(steps=len(steps),total=rec['count'],tokens=sum(r['token_count'] for r in steps),
             max_grad_error=max(r['error'] for r in steps),shift=steps[0]['shift'],delta=rec['delta'],
             loss0=steps[0]['loss'],after=steps[0]['after'])
    for file in f.glob('*.jsonl'):
        if file.name=='steps.jsonl':continue
        z=rows(file)
        expected=dev if 'dev' in file.name else data
        if file.name=='short_train.jsonl':
            expected=[v for v in data if v['i'] in steps[0]['people']]
        if file.name=='short_dev.jsonl':expected=dev[:16]
        if file.name=='next.jsonl':expected=[v for v in data if v['i'] in m['learners']]
        assert [v['id'] for v in z]==[v['id'] for v in expected]
        for v in z:
            t=tr[v['id']]
            assert v['prompt']==t['prompt'] and t['prediction']==v['prediction'] and len(v['tokens'])<=192
            assert tok.decode(v['tokens'],skip_special_tokens=True)==v['content']
            add(out/'claims.jsonl',dict(i=t['i'],file=file.name,statement=truth(t,v['content']),limit=len(v['tokens'])==192))
    write(out/'summary.json',checks)
    print(checks)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
