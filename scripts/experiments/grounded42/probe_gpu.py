"""Use exactly tr.frozen as in joint42. No generation, optimizer, feedback labels or updates."""
import os
import time
import json
import torch
from safetensors.torch import save_file
from boot import tr,warm,parent,start,net,tok,params,read,out,cfg

def score(p,seq,focus,proof,tag):
    z=tr.frozen(net,p,seq)
    assert len(z)==len(seq) and not z.requires_grad and torch.isfinite(z).all()
    t=torch.tensor(seq,device=z.device)[:,None]
    u=z.float().gather(1,t).flatten()
    normalizer=z.float().logsumexp(-1)
    probs=z.float().log_softmax(-1).gather(1,t).flatten()
    assert (probs-u+normalizer).abs().max()<1e-4
    data=dict(token_logit=u.tolist(),log_z=normalizer.tolist(),lp=probs.tolist(),
              first=len(p)-1,last=len(p)+len(seq)-2)
    if tag:
        proof[tag]=z[focus].contiguous().detach().cpu().clone()
        one=tr.frozen(net,p+seq[:focus],[seq[focus]])[0]
        # Forward shape may change rounding, but changing the next token at the same shape must do nothing.
        if tag.endswith('_clean_sample'):
            assert torch.equal(one,tr.frozen(net,p+seq[:focus],[(seq[focus]+1)%10000])[0])
        data.update(focus=focus,index=len(p)+focus-1,shape_delta=(z[focus].float()-one.float()).abs().max().item())
    return data

@torch.no_grad()
def run():
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.use_deterministic_algorithms(True)
    net.eval()
    tasks=read('probe')
    assert len(tasks)==(4 if cfg['smoke'] else 128)
    proof={}
    for i,x in enumerate(tasks,1):
        assert x['i']==i and list(x['prompts'])==cfg['conditions']
        result=dict(i=i,id=x['id'],conditions={})
        for name,msg in x['prompts'].items():
            p=tr.op.ids(tok,msg)
            assert len(p)+max(len(x['sample']),len(x['target']))<=32768
            rec=dict(prompt=p)
            for side in ('sample','target'):
                k=x['focus'][side]
                rec[side]=score(p,x[side],k,proof,f'{i}_{name}_{side}' if i<5 else '')
            result['conditions'][name]=rec
        tr.append(out/'measurements.jsonl',result)
        if i%8==0 or cfg['smoke']:print('measured',i,round(time.time()-start,2),flush=True)
    warm.audit(net,parent,initial=True)
    assert len(params)==392 and not any(p.grad is not None for p in net.parameters())
    save_file(proof,out/'anchor.safetensors')
    (out/'done.json').write_text(json.dumps(dict(n=len(tasks),teacher=warm.validate(parent),steps=0,
        n_positions=sum((len(t['sample'])+len(t['target']))*len(t['prompts']) for t in tasks),
        gradients=0,elapsed=time.time()-start,torch=torch.__version__,dtype=str(next(iter(proof.values())).dtype),
        peak=torch.cuda.max_memory_allocated(),deterministic=True),allow_nan=False))
run()
