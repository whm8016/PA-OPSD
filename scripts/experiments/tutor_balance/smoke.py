"""Two real failure pairs, one actual update, two separate transfer probes."""
from .engine import Engine,room
from .objective import check_batch
from ..tutor_admit.dk import main
from ..tutor_repair.task import read,rows,write,digest,Path

def dataset(b,src):
    d=b/src
    cfg=read(d/'manifest.json')
    assert cfg['plan']==digest(b/'预注册.md') and cfg['parent']==read(b/'binding.json')['parent']
    assert cfg['worker']==digest(Path(__file__).with_name('source.py'))
    assert all(digest(d/n)==s for n,s in cfg['files'].items())
    data=rows(d/'pairs.jsonl')
    assert len(data)==cfg['n']
    return [t for t in data if t['i']!=66]

def run(o,source):
    import torch
    o.mkdir()
    data=dataset(o.parent,source)
    fit,hold=check_batch(data)
    ts=fit+hold
    write(o/'batch.json',dict(fit=[t['i'] for t in fit],hold=[t['i'] for t in hold],source=source,sha=digest(o.parent/source/'manifest.json'),
                               quality=digest(o.parent/'训练前复核.md'),usable=[t['i'] for t in data]))
    net=Engine(o,ts)
    before=[net.gap(t,'initial') for t in ts]
    assert net.frozen() and torch.equal(net.start,net.flat())
    write(o/'zero.json',dict(margins=before,steps=0,frozen=True))
    print('zero',before,flush=True)
    grads=[net.gradient(t,at,at) for t,at in zip(fit,before[:2],strict=True)]
    g=(grads[0]+grads[1])/2
    h,m=(v.double() for v in grads)
    sim=float(torch.dot(h,m)/h.norm()/m.norm())
    assert torch.equal(net.start,net.flat()) and net.frozen()
    norm=float(g.double().norm())
    lr=.02/norm
    new=net.start-lr*g
    net.put(new)
    assert torch.equal(net.flat(),new) and net.frozen()
    change=float((new-net.start).double().norm())
    assert abs(change-.02)<1e-6
    after=[net.gap(t,'updated') for t in ts]
    delta=[y-x for x,y in zip(before,after,strict=True)]
    net.net.save_pretrained(o/'adapter',safe_serialization=True,save_embedding_layers=False)
    from safetensors.torch import load_file
    state=load_file(str(o/'adapter/adapter_model.safetensors'))
    assert len(state)==392 and all(torch.equal(p.detach().cpu(),state.pop(k.replace('.default.','.'))) for k,p in net.params.items())
    write(o/'step.json',dict(steps=1,lr=lr,grad=norm,cosine=sim,change=change,delta=delta,after=after,
        weights=digest(o/'adapter/adapter_model.safetensors'),changed=int(torch.count_nonzero(new-net.start))))
    print('updated',lr,change,delta,flush=True)
    net.put(net.start)
    net.generate(hold,'parent')
    net.put(new)
    net.generate(hold,'student')
    assert net.frozen() and torch.equal(new,net.flat())
    write(o/'done.json',dict(api=0,steps=1,n=2,bs=2,peak=torch.cuda.max_memory_allocated(),frozen=True,
          sha={f.name:digest(f) for f in o.iterdir() if f.is_file()}))

if __name__=='__main__':main(run)
