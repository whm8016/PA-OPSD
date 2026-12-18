"""Ablate a single loss term without changing the forward pass, order or denominator."""
import sys,math
from pathlib import Path
import torch
import torch.nn.functional as F
import engine as e
from learn import forward
from loss import masked
from task import read,write,add,digest,rows

@torch.no_grad()
def probe(name,batches,pairs,people):
    e.net.eval()
    for k,xs in enumerate(batches):
        z,y=forward(xs)
        alt,yy=forward(xs,True)
        assert torch.equal(y,yy)
        shift=float((z-alt)[y!=-100].abs().max())
        assert shift<2.5
        del alt
        for j,x in enumerate(xs):
            row=z[j,-len(x['step']):]
            chosen=y[j,-len(x['step']):]
            assert chosen.tolist()==x['step']
            logits=row.gather(1,chosen[:,None])[:,0]
            ranks=1+(row>logits[:,None]).sum(1)
            raw=row[0,x['previous']]
            add(e.O/'forced.jsonl',dict(model=name,batch=k,i=x['i'],shift=shift,
                loss=F.cross_entropy(row,chosen,reduction='none').tolist(),rank=ranks.tolist(),
                argmax=row.argmax(-1).tolist(),target=x['step'],previous=x['previous'],
                margin=float(logits[0]-raw),best_gap=(row.max(-1).values-logits).tolist()))
    for j in range(0,len(pairs),4):
        group=pairs[j:j+4]
        query=[people[r['i']]['prompt']+r['prefix'] for r in group]
        ids,m=e.pack(query)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            res=e.net(input_ids=ids,attention_mask=m,position_ids=(m.cumsum(1)-1).clamp_min(0),logits_to_keep=1,use_cache=False).logits[:,0].float()
        for z,r in zip(res,group):
            add(e.O/'forks.jsonl',dict(model=name,i=r['i'],win=r['win'],lose=r['lose'],win_logit=float(z[r['win']]),
                lose_logit=float(z[r['lose']]),top=int(z.argmax()),win_rank=int((z>z[r['win']]).sum())+1))
    print('PROBED',name,flush=True)

def train_step(tag,params,opt,xs,omit):
    e.net.train()
    assert e.net.is_gradient_checkpointing and len(xs)==4
    opt.zero_grad(set_to_none=True)
    z,y=forward(xs)
    with torch.no_grad():
        alt,yy=forward(xs,True)
        shift=float((z-alt)[y!=-100].abs().max())
        assert torch.equal(y,yy) and shift<2.5
        del alt
    active=z.new_tensor([x['i']!=omit for x in xs])
    valid=y.ne(-100)
    assert active.sum()>=3 and (valid.sum(1)>0).all()
    z.retain_grad()
    loss,per=masked(z,y,active)
    loss.backward()
    with torch.no_grad():
        expected=z.softmax(-1)
        a,b=torch.where(valid)
        expected[a,b,y[a,b]]-=1
        expected*=valid[:,:,None]*active[:,None,None]/(4*valid.sum(1)[:,None,None])
        err=float((z.grad-expected).abs().max())
        assert err<2e-6 and not z.grad[~valid].count_nonzero() and not z.grad[active==0].count_nonzero()
        assert all(p.grad is None for p in e.net.parameters() if not p.requires_grad)
        del expected
        norm=float(torch.nn.utils.clip_grad_norm_(params,1.0))
        assert math.isfinite(norm) and norm>0
        opt.step()
        after,ay=forward(xs)
        assert torch.equal(y,ay)
        l2=F.cross_entropy(after.transpose(1,2),y,reduction='none').sum(1)/valid.sum(1)
        add(e.O/'steps.jsonl',dict(tag=tag,people=[x['i'] for x in xs],omit=omit,active=active.tolist(),labels=y.tolist(),
           tokens=int((valid.sum(1)*active).sum()),shift=shift,error=err,loss=float(loss),per=per.tolist(),after=l2.tolist(),
           lr=opt.param_groups[0]['lr'],norm=norm,grad=z.grad.norm(dim=-1).tolist()))
    print('STEP',tag,float(loss.detach()),norm,flush=True)

def run():
    assert __debug__
    m=read(e.D/'manifest.json')
    assert m['stage']==sys.argv[1]
    for f,h in m['files'].items():assert digest(e.D/f)==h
    e.load()
    write(e.O/'generation_defaults.json',e.net.generation_config.to_dict())
    assert m['parent']==e.WEIGHT and all(d.p==0 for d in e.net.modules() if isinstance(d,torch.nn.Dropout))
    pupils=rows(e.D/'train.jsonl')
    ids={v['i']:v for v in pupils}
    assert len(ids)==len(pupils)==34 and all(e.op.ids(e.tok,v['public'])==v['prompt'] for v in pupils)
    batches=read(e.D/'lessons.json')
    for x in sum(batches,[]):
        assert x['prompt']==ids[x['i']]['prompt'] and e.tok.decode(x['step'])==x['hint']
        assert e.tok.decode(x['prefix'])==x['sentence']
    pairs=read(e.D/'pairs.json')
    write(e.O/'setup.json',dict(entry=digest(__file__),learn=digest('learn.py'),loss=digest('loss.py'),mode=m['mode'],arms=m['arms']))
    if m['mode']=='probe':
        assert not m['arms'] and m['lr']==0
        for n,h in m['snapshots'].items():
            folder=e.START if n=='parent' else Path('../../tutor_transfer_20261216_r1')/n/'result/live'
            assert digest(folder/e.W)==h
            e.restore(folder)
            probe(n,batches,pairs,ids)
            if n=='parent':e.infer(pupils,n,limit=192,bs=16)
            e.audit(folder,True)
    else:
        assert m['mode'] in ('short','drop') and m['lr']==1e-5
        short=m['mode']=='short'
        for omit in m['arms']:
            tag='full' if omit is None else 'omit'+str(omit)
            e.net.zero_grad(set_to_none=True)
            e.restore(e.START)
            params=[p for p in e.net.parameters() if p.requires_grad]
            assert len(params)==392 and all(p.dtype==torch.float32 for p in params)
            start=torch.cat([p.detach().flatten() for p in params])
            opt=torch.optim.AdamW(params,lr=m['lr'],weight_decay=0.)
            steps=batches[:1 if short else 2]
            assert sum(x['i']==omit for x in sum(steps,[]))==int(omit is not None)
            for xs in steps:train_step(tag,params,opt,xs,omit)
            assert all(int(opt.state[p]['step'])==len(steps) for p in params)
            delta=torch.cat([p.detach().flatten() for p in params])-start
            changes=e.audit(e.START)
            folder=e.O/tag
            e.net.save_pretrained(folder,selected_adapters=['default'])
            sha=digest(folder/e.W)
            exact=sha==(m['one'] if short else m['snapshots']['phase01'])
            write(e.O/(tag+'_receipt.json'),dict(tag=tag,sha=sha,count=len(steps),delta=float(delta.norm()),
                 effective=math.sqrt(sum(v*v for v in changes)),exact=exact,omit=omit,frozen=True))
            e.peft.set_peft_model_state_dict(e.net,e.warm.weights(folder),adapter_name='default')
            assert torch.equal(torch.cat([p.detach().flatten() for p in params])-start,delta)
            del opt,start,delta
            # One complete deployment batch for pilot. All 34 for formal interventions.
            e.infer(pupils[:16] if short else pupils,tag,limit=192,bs=16)
            e.audit(e.START)
    write(e.O/'done.json',dict(peak=torch.cuda.max_memory_allocated(),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
