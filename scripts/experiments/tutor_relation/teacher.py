"""No weights updated. Pair two teachers with the same LoRA and user prompt."""
from ..tutor_balance.engine import Engine
from ..tutor_repair.task import read,rows,digest,write,Path,add,status
import sys
def run(o,inputs):
    import torch
    d=o.parent/inputs
    manifest=read(d/'manifest.json')
    assert all(digest(d/k)==v for k,v in manifest['sha'].items())
    assert digest(o.parent/'预注册.md')==manifest['plan']
    ts=rows(d/'prompts.jsonl')
    o.mkdir()
    net=Engine(o,[])
    for j in range(0,len(ts),2):
        a,c=ts[j:j+2]
        assert a['id']==c['id'] and a['public'][1:]==c['public'][1:]
        for t in (a,c):
            ids=net.tok.apply_chat_template(t['public'],tokenize=True,add_generation_prompt=True)
            if isinstance(ids,dict) or hasattr(ids,'keys'):ids=ids['input_ids']
            assert ids==t['prompt'] and len(ids)<=2200
        net.generate([a,c],'drafts')
        r=rows(o/'drafts.jsonl')[-2:]
        for t,y in zip([a,c],r,strict=True):
            assert t['prompt']==y['prompt'] and t['id']==y['id']
            assert net.tok.decode(y['tokens'],skip_special_tokens=True)==y['content']
            assert all(y[k]==v for k,v in status(t,y['content']).items())
        assert net.frozen() and torch.equal(net.flat(),net.start)
        add(o/'checks.jsonl',dict(step=j//2,i=a['i'],weights_unchanged=True,n=[len(x['tokens']) for x in r]))
    write(o/'done.json',dict(steps=0,n=len(ts),manifest=digest(d/'manifest.json'),sha=digest(o/'drafts.jsonl'),peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
