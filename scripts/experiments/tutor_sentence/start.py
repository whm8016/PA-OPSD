"""Zero-update deployment messages, validation without privileged data."""
import sys
from ..tutor_balance.engine import Engine,room
from ..tutor_repair.task import Path,digest,read,rows,write,add,status
def generate(net,ts,key,bs=3):
    import torch
    assert ts and not (net.o/(key+'.jsonl')).exists()
    before=net.flat()
    for j in range(0,len(ts),bs):
        part=ts[j:j+bs]
        for t in part:
            assert net.tok.apply_chat_template(t['public'],tokenize=True,add_generation_prompt=True)==t['prompt']
        net.generate(part,key)
        for x,t in zip(rows(net.o/(key+'.jsonl'))[j:],part,strict=True):
            assert all(x[k]==t[k] for k in ['id','prompt','prediction','i'])
            assert all(x[k]==v for k,v in status(t,x['content']).items())
            assert net.tok.decode(x['tokens'],skip_special_tokens=True)==x['content']
        assert net.frozen() and torch.equal(net.flat(),before)
        add(net.o/'inference.jsonl',dict(key=key,ids=[t['i'] for t in part],max_allocated=torch.cuda.max_memory_allocated(),unchanged=True))
def run(o):
    o.mkdir()
    d=o.parent
    cfg=read(d/'binding.json')
    src=d/'panel01'
    assert all(digest(src/k)==v for k,v in cfg['files'].items())
    net=Engine(o,[])
    for name in ['fit','reserve']:
        generate(net,rows(src/(name+'.jsonl')),name)
    write(o/'done.json',dict(steps=0,sha={f.name:digest(f) for f in o.glob('*.jsonl')}))
if __name__=='__main__':run(Path(sys.argv[1]))
