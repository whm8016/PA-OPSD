"""Frozen Joint-42 + trainable low-rank output residual on BUPT. No API."""
import sys,json,math,hashlib
from pathlib import Path
import torch
from transformers import AutoTokenizer
from safetensors.torch import load_file,save_file
from .fit import fit,read,write,sha,ARMS
from .sham import permute
from .cache import data
from ..study_cards.grounded_opd.order_readout import emit
from ..study_cards.plan_a.train import op
from ..action_distillation.mlp import reduce_mlp_peak

def condense(z,y,v):
    z=z.float()
    arg=z.argmax(1)
    base=z.gather(1,y[:,None]).flatten()
    editable=z[:,v]
    z[:,v]=-torch.inf
    other,idx=z.max(1)
    return dict(logits=editable,base=base,other=other,idx=idx,rest=z.logsumexp(1)),arg

@torch.inference_mode()
def table(model,rows,vocab,out):
    cap=[];lens=[];raw=[];ys=[];diff=[]
    dev=next(model.parameters()).device
    v=vocab.to(dev)
    mapping={k:i for i,k in enumerate(vocab.tolist())}
    for i,x in enumerate(rows):
        p=x['prompt']+x['prefix']
        for j,y in enumerate(x['edits']):
            def keep(module,inputs,output):cap.append(inputs[0][0,-len(y):].detach().float().clone())
            layer=model.get_output_embeddings()
            handle=layer.register_forward_hook(keep)
            try:z=op.logits(model,p,y)
            finally:handle.remove()
            assert z.shape==(len(y),layer.out_features) and len(cap)==1
            h=cap.pop()
            assert len(h)==len(y)
            compressed,arg=condense(z,torch.tensor(y,device=dev),v)
            h=h/h.square().mean(1,keepdim=True).sqrt().clamp_min(1e-8)
            compressed['h']=h
            raw.append({k:t.cpu() for k,t in compressed.items()})
            ys.extend(y);lens.append(len(y))
            if j==0:
                first=arg[0].item()
            elif first!=arg[0].item():diff.append([i,j,first,arg[0].item()])
            del z,h,compressed
        if i%8==0:print('extract',x['split'],i+1,flush=True)
    t={k:torch.cat([r[k] for r in raw]) for k in raw[0]}
    t.update(lens=torch.tensor(lens),y=torch.tensor(ys),vocab=vocab,rows=torch.tensor([mapping.get(y,-1) for y in ys]))
    save_file(t,out)
    write(out.with_suffix('.rounding.json'),diff)
    with torch.inference_mode(False):
        return {k:x.clone() for k,x in load_file(out).items()}

def residual(adapter):
    def hook(module,inputs,output):
        h=inputs[0].float()
        z=output.float()
        h=h/h.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8)
        z[...,adapter['vocab']]+=(h@adapter['A'])@adapter['B']
        return z
    return hook

def run(loc,small):
    torch.set_num_threads(3)
    src=Path('inputs')
    cfg=read(src/'replay.json')
    for f,h in cfg['files'].items():assert sha(Path(f))==h
    out=Path('smoke' if small else 'formal')
    if not small:
        short=read(Path('smoke/receipt.json'))
        assert short['steps']==1 and short['n']==4 and short['cfg']==cfg and short['base_equal']==4
    out.mkdir()
    cfg0=read(src/'cfg.json')
    rev=op.verified_base(Path('pin'),loc)['base_revision']
    assert rev=='a09a35458c702b33eeacc393d103063234e8bc28'
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True)
    model=op.baseline.new_student(loc)
    reduce_mlp_peak(model,training_only=True)
    old=Path('..')/cfg0['paths']['joint42']
    path=old/'adapter'
    wf=path/'adapter_model.safetensors'
    assert sha(wf)==cfg0['hashes']['joint42']==cfg['adapter']
    model.load_adapter(str(path),adapter_name='prior')
    model.set_adapter('prior')
    model.eval().requires_grad_(False)
    def check():
        weights=load_file(str(wf))
        assert not any(p.requires_grad for p in model.parameters())
        for k,t in model.named_parameters():
            if '.prior.' in k:assert torch.equal(t.cpu(),weights.pop(k.replace('.prior.','.')))
        assert not weights and model.active_adapter=='prior' and sha(wf)==cfg['adapter']
    check()
    allrows=data(src/'edits')
    dev=[json.loads(l) for l in (src/'dev.jsonl').read_text('utf8').splitlines()]
    orig=[json.loads(l) for l in (old/'generate/responses.jsonl').read_text('utf8').splitlines()]
    assert len(orig)==len(dev)==140 and len(allrows)==81
    for r,o in zip(dev,orig,strict=True):
        assert r['id']==o['id'] and r['prediction']==o['prediction'] and op.ids(tok,r['public'])==o['prompt']
    for x in allrows:
        assert op.ids(tok,x['public'])==x['prompt']
        for text,y in zip(x['texts'],x['edits'],strict=True):
            ids=tok.encode(text,add_special_tokens=False)
            assert ids[:len(ids)-x['tail']]==x['prefix']+y and len(ids)+len(x['prompt'])<=32768
    assert emit(model,tok,dev[:4],out/'replay.jsonl')==orig[:4]
    tr,local=allrows[:43],allrows[43:]
    if small:tr,local,dev=tr[:4],local[:4],dev[:4]
    vocab=torch.tensor(sorted({z for x in tr for y in x['edits'] for z in y}))
    assert len(vocab)==(81 if small else 380)
    t=table(model,tr,vocab,out/'train.safetensors')
    u=table(model,local,vocab,out/'probe.safetensors')
    for arm in ARMS:fit(t,u,out,arm,1216,small)
    sham=out/'sham';sham.mkdir()
    for arm in ['ce','live']:fit(permute(t,[0,2,1]),u,sham,arm,1216,small)
    nstep=1 if small else 33
    for arm in ['ce','fixed','live']:
        rec=read(out/f'1216_{arm}.json')
        assert len(rec['steps'])==nstep and rec['distance']>0
        adapter=load_file(out/f'1216_{arm}.safetensors',device='cuda:0')
        hook=model.get_output_embeddings().register_forward_hook(residual(adapter))
        try:
            with torch.inference_mode():
                x=tr[0]
                pred=op.logits(model,x['prompt']+x['prefix'],x['edits'][1]).float()
                values=pred.log_softmax(1).gather(1,torch.tensor(x['edits'][1],device=pred.device)[:,None])
                gap=abs(values.mean().item()-rec['epochs'][-1]['train']['mean'][0][1])
                assert gap<.01,gap
                print('native',arm,gap,flush=True)
                del pred,values
            emit(model,tok,dev,out/(arm+'.jsonl'))
        finally:hook.remove()
        check()
    write(out/'receipt.json',dict(n=len(dev),base_equal=4,revision=rev,cfg=cfg,steps=nstep,
        gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated(),
        hashes={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}))
if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ('smoke','formal')
    run(Path(sys.argv[1]),sys.argv[2]=='smoke')
