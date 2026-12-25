"""Match the legacy four-row batch and hold the emitted five tokens fixed for every equation."""
from pathlib import Path
import torch,json,time
import gpu_shared as gs, legacy_plan as leg
from gpu import load,digest,save
from handoff_gpu import score

def load_four(out,adapter):
    import transformers,peft,bitsandbytes
    pin=load('bind.json')
    assert pin['api']==pin['planned_updates']==0 and torch.cuda.device_count()==1
    assert all(digest(k)==v for k,v in pin['files'].items())
    assert pin['parent']=={n:digest(adapter/n) for n in pin['parent']}
    s=dict(api=0,updates=0,training=False,base=pin['base'],seed=pin['seed'],files=pin['files'],
        adapter=pin['parent']['adapter_model.safetensors'],cfg=pin['parent']['adapter_config.json'])
    leg.OUT=out/'legacy';leg.OUT.mkdir()
    save(Path('spec.json'),s)
    net,tok,audit=leg.model_init(s)
    assert net.is_loaded_in_4bit and not net.training
    source=load(leg.OUT/'config.json')
    assert source['loaded']==392 and source['adapter']==s['adapter']
    layers=[m for m in net.modules() if isinstance(m,bitsandbytes.nn.Linear4bit)]
    assert len(layers)==196 and all(m.weight.quant_type=='nf4' and m.weight.compress_statistics for m in layers)
    assert all(m.compute_dtype==torch.bfloat16 for m in layers)
    assert gs.signature(net,'test')==pin['snapshot']
    cfg=dict(stage=pin['stage'],api=0,seed=pin['seed'],torch=torch.__version__,peft=peft.__version__,
           transformers=transformers.__version__,device=torch.cuda.get_device_name(),parent=pin['parent'],
           dtype='nf4',compute_dtype='bf16',quantized=len(layers),bnb=bitsandbytes.__version__,attention='sdpa',
           sha=digest('bind.json'),snapshot=pin['snapshot'],trainable=0,training=False,adapter_tensors=audit())
    save(out/'config.json',cfg)
    state=gs.fixed_versions(net)
    def done():
        assert audit()==392 and gs.fixed_versions(net)==state and gs.signature(net,'test')==pin['snapshot']
        return pin['snapshot']
    return net,tok,pin,cfg,done

def run(out,base,adapter):
    pin=load('bind.json')
    if pin['variant']=='nf4':
        net,tok,pin,cfg,done=load_four(out,adapter)
    else:
        assert pin['variant']=='bf16'
        net,tok,pin,cfg,static=gs.initialize(out,base,adapter,False)
        def done():return gs.check_model(net,pin['snapshot'],static,False)
    assert cfg['dtype']==pin['variant'] and not net.training and not cfg['trainable']
    cases=[json.loads(z) for z in Path('tasks.jsonl').read_text('utf8').splitlines()]
    assert len(cases)==pin['size']
    start=time.monotonic()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for c in cases:
            i=c['idx'];j=c['row'];batch=c['batch'];x=batch[j]
            assert len(batch)==4 and 0<=j<4 and x['ids']==c['prompt'] and x['options']==c['options']
            assert tok.apply_chat_template(c['messages'],tokenize=True,add_generation_prompt=True)==x['ids']
            assert len(c['frozen'])==5 and all(v in opt for v,opt in zip(c['frozen'],x['options'],strict=True))
            many=leg.plan(net,tok,batch)[j]
            single=leg.plan(net,tok,[x])[0]
            frozen=c['prompt']+c['frozen']
            scores=[score(net,frozen+tail,c['targets']) for tail in c['tails']]
            gs.append(out/'reply.jsonl',dict(idx=i,group=many,single=single,frozen=c['frozen'],scores=scores))
            print(i,cfg['dtype'],len(frozen),round(time.monotonic()-start,1),flush=True)
    snapshot=done()
    save(out/'done.json',dict(n=len(cases),teacher=snapshot,updates=0,api=0,unchanged=True,seconds=time.monotonic()-start))
if __name__=='__main__':gs.execute(run)
