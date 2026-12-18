"""Single-source gradient predictions tested against independent one-step copies."""
import sys,hashlib
from .smoke import Engine,dataset
from ..tutor_repair.task import Path,read,write,add,digest,rows,q,split,H

def questions(t):
    from ..tutor_transfer.exposure import stem
    now,card,_=split(t)
    return {k for e in [now]+card[H] for k in [('q',q(e)),('s',stem(e))]}

def geometry(a,b):
    import torch
    x=a.double();y=b.double()
    cos=float(torch.dot(x,y)/x.norm()/y.norm())
    return cos,.02*cos*y.norm().item()/5

def sig(x):
    return hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()

def trial(o,source,check):
    import torch
    root=o.parent
    passed=read(root/check/'passed.json')
    assert passed['source']==digest(root/'smoke02/done.json') and passed['code']==digest(Path(__file__).with_name('audit.py'))
    cfg=read(root/'smoke02/config.json')
    assert all(cfg['source'][k]==digest(Path(__file__).with_name(k)) for k in ['smoke.py','engine.py','objective.py','source.py'])
    data=dataset(root,source)
    assert [t['i'] for t in data]==read(root/'smoke02/batch.json')['usable']
    o.mkdir()
    ids=[t['i'] for t in data]
    clean={(i,j) for i,t in enumerate(data) for j,u in enumerate(data) if not questions(t)&questions(u)}
    assert len(clean)==36
    write(o/'batch.json',dict(ids=ids,disjoint=sorted((ids[i],ids[j]) for i,j in clean),source=digest(root/source/'manifest.json'),
        plan=digest(root/'跨题核验.md'),check=digest(root/check/'passed.json')))
    net=Engine(o,data)
    ref=[net.gap(t,'initial') for t in data]
    expected={r['i']:r['gap'] for r in rows(root/'smoke02/forward.jsonl') if r['stage']=='initial'}
    assert all(ref[ids.index(i)]==v for i,v in expected.items())
    gs=[net.gradient(t,u,u) for t,u in zip(data,ref,strict=True)]
    assert torch.equal(net.flat(),net.start) and net.frozen()
    for i,g in enumerate(gs):
        for j,h in enumerate(gs):
            cs,pred=geometry(g,h)
            add(o/'pred.jsonl',dict(i=ids[i],j=ids[j],disjoint=(i,j) in clean,cosine=cs,pred=pred))
    net.put(net.start)
    reset=[net.gap(t,'reset') for t in data]
    assert reset==ref
    write(o/'zero.json',dict(ref=ref,reset=reset,start=sig(net.start),pred=digest(o/'pred.jsonl')))
    for i,(t,g) in enumerate(zip(data,gs,strict=True)):
        norm=g.double().norm().item()
        lr=.02/norm
        target=net.start-lr*g
        net.put(target)
        actual=net.flat()
        step=(actual-net.start).double().norm().item()
        assert abs(step-.02)<1e-6 and torch.equal(actual,target) and net.frozen()
        for j,u in enumerate(data):
            after=net.gap(u,'train_'+str(ids[i]))
            add(o/'effects.jsonl',dict(i=ids[i],j=ids[j],initial=ref[j],after=after,delta=after-ref[j]))
        assert net.frozen() and torch.equal(net.flat(),actual)
        add(o/'steps.jsonl',dict(i=ids[i],norm=step,lr=lr,grad=norm,sha=sig(actual),direction=sig(g)))
        other=net.start-(.02002/norm)*g
        net.put(other)
        assert torch.equal(net.flat(),other) and abs((other-net.start).double().norm().item()-.02002)<1e-6
        for j,u in enumerate(data):
            if (i,j) in clean:
                v=net.gap(u,'sensitivity_'+str(ids[i]))
                add(o/'sensitivity.jsonl',dict(i=ids[i],j=ids[j],delta=v-ref[j],step=.02002,sha=sig(other)))
        assert net.frozen()
        net.put(net.start)
        assert torch.equal(net.flat(),net.start)
        print('verified',ids[i],step,flush=True)
    write(o/'done.json',dict(independent_steps=len(gs),inherited=0,api=0,peak=torch.cuda.max_memory_allocated(),
            sha={f.name:digest(f) for f in o.iterdir() if f.is_file()}))

if __name__=='__main__':trial(Path(sys.argv[1]),*sys.argv[2:])
