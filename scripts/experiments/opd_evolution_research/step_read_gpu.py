"""Post-training mathematical contrasts. One public prompt. No outcome labels on the device."""
from pathlib import Path
import json,time,torch
import gpu_shared as gs
from gpu import save
from probe_gpu import aligned,verify
from free_gpu import assign

@torch.no_grad()
def run(out,base,adapter):
    net,tok,pin,cfg,static=gs.initialize(out,base,adapter,False)
    torch.use_deterministic_algorithms(True)
    tests=[json.loads(r) for r in Path('tasks.jsonl').read_text('utf8').splitlines()]
    assert len(tests)==pin['size'] and not cfg['trainable'] and pin['planned_updates']==0
    assert not net.training and not torch.is_grad_enabled() and pin['scope']=='stored_step'
    assert list(pin['weights'])[0]=='origin' and len(pin['weights'])==17
    seen={};n=steps=0;start=time.time()
    for key,w in pin['weights'].items():
        assign(net,w,pin['snapshot'],adapter)
        layers=[m for m in net.modules() if hasattr(m,'lora_A') and 'default' in m.lora_A]
        assert len(layers)==196 and not any(m.disable_adapters or m.training for m in layers)
        for i,x in enumerate(tests):
            assert set(x)=={'id','idx','q','prompt','prefix','answers'}
            p=x['prompt']
            assert tok.apply_chat_template(p['messages'],tokenize=True,add_generation_prompt=True)==p['ids']
            seq=p['ids']+x['prefix']
            assert not set(cfg['stops'])&set(x['prefix'])
            diag=verify(net,seq,x['answers'],tok.pad_token_id) if i==0 else None
            values,check=aligned(net,seq,x['answers'],tok.pad_token_id)
            gs.append(out/'scores.jsonl',dict(id=x['id'],idx=x['idx'],q=x['q'],model=key,
                      offset=len(seq)-1,obs=values,probe=diag,**check))
            n+=1;steps+=sum(len(t['lp']) for t in values)
        seen[key]=gs.check_model(net,w['weights'],static,False)
        print(key,n,steps,round(time.time()-start,1),flush=True)
    assign(net,pin['weights']['origin'],pin['snapshot'],adapter)
    restored=gs.check_model(net,pin['snapshot'],static,False)
    save(out/'done.json',dict(api=0,updates=0,unchanged=True,n=n,terms=steps,weights=seen,
                             restored=restored,seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':gs.execute(run)
