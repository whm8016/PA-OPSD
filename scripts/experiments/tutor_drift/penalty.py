"""Observe greedy decoding with Qwen's active generation-time repetition penalty."""
import torch
from safetensors.torch import save_file
from ..study_cards.grounded_opd.order_readout import emit
from ..study_cards.plan_a.train import op

def penalize(z,seen):
    return torch.where(seen,torch.where(z<0,z*1.05,z/1.05),z)

@torch.inference_mode()
def observe(model,tok,panel,prior,ads,target):
    assert model.generation_config.repetition_penalty==1.05
    base=model.get_output_embeddings()
    v=ads['live']['vocab']
    assert all(torch.equal(z['vocab'],v) for z in ads.values())
    saved=[]
    def keep(layer,inputs,output):
        h=inputs[0].float()
        assert h.ndim==3 and h.shape[1]==1
        h=h/h.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8)
        z=output[:,0].float()
        mask=seen[:,v]
        adjusted=penalize(z,seen)
        y=adjusted.argmax(1)
        rec=dict(raw=z.argmax(1),seen=mask,y=y,logits=z[:,v])
        adjusted[:,v]=-torch.inf
        other,idx=adjusted.max(1)
        rec.update(other=other,idx=idx)
        for name,w in ads.items():
            part=h@w['A']
            rec[name]=part[:,0,:]
            edit=rec['logits']+(part@w['B'])[:,0,:]
            top,k=penalize(edit,mask).max(1)
            token=v[k]
            rec[name+'_top']=torch.where((top>other)|((top==other)&(token<idx)),token,idx)
        saved.append(rec)
        seen.scatter_(1,y[:,None],True)
    handle=base.register_forward_hook(keep)
    try:
        for off in range(0,len(panel),4):
            saved.clear()
            batch=panel[off:off+4]
            prompts=[op.ids(tok,r['public']) for r in batch]
            width=max(map(len,prompts))
            ids=torch.tensor([[tok.eos_token_id]*(width-len(row))+row for row in prompts],device=v.device)
            seen=torch.zeros((len(batch),base.out_features),device=v.device,dtype=torch.bool)
            seen.scatter_(1,ids,True)
            out=target/f'batch{off:03d}'
            arr=emit(model,tok,batch,out.with_suffix('.jsonl'))
            assert prior[off:off+4]==arr
            n=[len(x['tokens']) for x in arr]
            assert max(n)==len(saved) and len(n)==4
            table={key:torch.stack([r[key] for r in saved],1).cpu().contiguous() for key in saved[0]}
            save_file(table,out.with_suffix('.safetensors'))
            misses=[(j,k,t,int(table['y'][j,k])) for j,x in enumerate(arr) for k,t in enumerate(x['tokens']) if table['y'][j,k]!=t]
            raw=sum(int((table['raw'][j,:s]!=table['y'][j,:s]).sum()) for j,s in enumerate(n))
            print('parent',off+4,sum(n),'raw',raw,'adjusted',len(misses),flush=True)
            assert not misses,misses[:3]
    finally:handle.remove()
