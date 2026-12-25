"""Matched left padding, fixed group positions. No force words, retries, judging or learning."""
import torch,time,json
from pathlib import Path
from contextlib import nullcontext
import gpu_shared as gs
from gpu import save,digest,load
from safetensors.torch import load_file

def assign(net,weight,initial,adapter):
    if weight.get('trial'):
        import re
        assert all(re.fullmatch(r'[a-zA-Z0-9_]+',weight[k]) for k in ('trial','key'))
        path=Path('..')/weight['trial']/'result'/weight['key']
    else:path=adapter
    assert all(digest(path/f)==v for f,v in weight['files'].items())
    params=load_file(str(path/'adapter_model.safetensors'))
    entries=gs.parameters(net,'default')
    assert len(params)==len(entries)==392
    for k,p in entries.items():
        ref=params.pop(k.replace('.default.','.'))
        assert p.dtype==ref.dtype==torch.float32
        p.copy_(ref)
    assert not params and gs.signature(net)==weight['weights']
    if not weight.get('trial'):assert weight['weights']==initial

@torch.no_grad()
def greedy(net,tok,cfg,rows,arm,limit,width,penalty):
    data=[r['prompts'][arm]['ids']+r['prefix']+r.get('trailer',[]) for r in rows]
    for r,v in zip(rows,data,strict=True):
        original=tok.apply_chat_template(r['prompts'][arm]['messages'],tokenize=True,add_generation_prompt=True)
        trailer=[]
        if 'trailer' in r:
            check=tok.apply_chat_template(r['prompts'][arm]['messages']+[dict(role='assistant',content=''),dict(role='user',content=r['request'])],
                                              tokenize=True,add_generation_prompt=True)
            assert check[:len(original)]==original
            trailer=check[len(original):]
            assert trailer[0]==tok.eos_token_id and r['trailer']==trailer
        assert original+r['prefix']+trailer==v
        assert not set(cfg['stops'])&set(r['prefix']) and len(v)<=width and width+limit<=4096
    ids=torch.full((len(rows),width),tok.eos_token_id,device='cuda',dtype=torch.long)
    mask=torch.zeros_like(ids)
    for j,x in enumerate(data):
        ids[j,-len(x):]=ids.new_tensor(x)
        mask[j,-len(x):]=1
    kw=dict(max_new_tokens=limit,use_cache=True,do_sample=False,repetition_penalty=penalty,
          pad_token_id=tok.eos_token_id,temperature=1.,top_p=1.,top_k=50,num_beams=1)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        y=net.generate(input_ids=ids,attention_mask=mask,**kw)
    assert torch.equal(y[:,:width],ids)
    for j,seq in enumerate(y[:,width:].tolist()):
        z=seq[:next((u+1 for u,v in enumerate(seq) if v in cfg['stops']),len(seq))]
        done=bool(z and z[-1] in cfg['stops'])
        assert (len(z)==limit or done) and all(x==tok.eos_token_id for x in seq[len(z):])
        yield dict(tokens=z,ended=done,content=tok.decode(z,skip_special_tokens=True),
                   offsets=[width-len(data[j]),len(data[j])],position=j,params=kw)
@torch.no_grad()
def run(out,base,adapter):
    net,tok,pin,cfg,static=gs.initialize(out,base,adapter,False)
    torch.use_deterministic_algorithms(True)
    tasks=[json.loads(x) for x in Path('tasks.jsonl').read_text('utf8').splitlines()]
    assert len(tasks)==pin['size'] and not cfg['trainable'] and pin['planned_updates']==0
    t=time.time();n=0;seen={};slots={};restoration={}
    bare=pin.get('teacher_mode','joint')=='base'
    assert not bare or list(pin['weights'])==['origin']
    for label,weight in pin['weights'].items():
        assign(net,weight,pin['snapshot'],adapter)
        with net.disable_adapter() if bare else nullcontext():
            layers=[q for q in net.modules() if hasattr(q,'lora_A') and 'default' in q.lora_A]
            assert len(layers)==196 and all(bool(q.disable_adapters)==bare for q in layers)
            slots[label]=dict(disabled=sum(int(q.disable_adapters) for q in layers),n=len(layers))
            generate_blocks(net,tok,pin,cfg,tasks,label,out,t,n)
            n+=len(tasks)*len(pin['conditions'])
            assert all(bool(q.disable_adapters)==bare for q in layers)
        assert all(not q.disable_adapters for q in layers)
        enabled=[name for name,x in net.named_parameters() if x.requires_grad]
        assert all(bare and '.lora_' in name and '.default.' in name for name in enabled)
        assert all(x.grad is None for x in net.parameters()) and not torch.is_grad_enabled()
        net.requires_grad_(False)
        restoration[label]=dict(restored=len(enabled),trainable=sum(x.numel() for x in net.parameters() if x.requires_grad))
        seen[label]=gs.check_model(net,weight['weights'],static,False)
    save(out/'done.json',dict(api=0,updates=0,n=n,unchanged=True,weights=seen,slots=slots,restoration=restoration,
       seconds=time.time()-t,peak=torch.cuda.max_memory_allocated()))
def generate_blocks(net,tok,pin,cfg,tasks,label,out,t,n):
    for start in range(0,len(tasks),pin['batch']):
        items=tasks[start:start+pin['batch']]
        width=max(len(z['ids'])+len(v['prefix'])+len(v.get('trailer',[])) for v in items for z in v['prompts'].values())
        for arm in pin['conditions']:
            for v,z in zip(items,greedy(net,tok,cfg,items,arm,pin['length'],width,pin['penalty']),strict=True):
                gs.append(out/'outputs.jsonl',dict(idx=v['idx'],q=v['q'],u=v['u'],k=v['k'],label=label,
                           arm=arm,width=width,batch=start//pin['batch'],**z))
                n+=1
        print(label,start+len(items),len(tasks),n,round(time.time()-t,2),flush=True)
if __name__=='__main__':gs.execute(run)
