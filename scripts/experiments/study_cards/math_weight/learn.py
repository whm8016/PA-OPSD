"""Fit both arms from exactly the same weights. Standalone script shipped with engine."""
import math,sys
import torch
import torch.nn.functional as F

def weights(arm,a,b):
    assert arm in ('equal','math') and math.isfinite(a) and math.isfinite(b)
    if arm=='equal' or a==b:return (.5,.5)
    return (.9,.1) if a>b else (.1,.9)

def objective(z,y,k,coef):
    assert len(z)==len(y) and 0<k<len(y) and coef>0
    return F.cross_entropy(z[k:],y[k:])*coef

def main():
    import engine as e
    from task import read,rows,write,digest,add,status
    e.load()
    net=e.net;D=e.D;O=e.O
    smoke=sys.argv[1].startswith('smoke')
    m=read(D/'manifest.json')
    assert m['lr']==1e-5 and m['seed']==e.SEED==1216 and m['plan']==digest('plan.md')
    train,held,dev=[rows(D/(tag+'.jsonl')) for tag in ('train','held','dev')]
    assert (len(train),len(held),len(dev))==(65,27,140)
    assert len({r['id'] for r in train+held+dev})==232
    fq=[{x['q'] for x in group} for group in (train,held,dev)]
    assert len(set.union(*fq))==sum(map(len,fq))
    for x in train+held+dev:
        assert x['prompt']==e.op.ids(e.tok,x['public']) and len(x['prompt'])+192<=32768
        if 'options' not in x:continue
        a,b=x['options'];k=x['k']
        assert 0<k and a['tokens'][:k]==b['tokens'][:k] and a['tokens'][k]!=b['tokens'][k]
        assert a['refs']==b['refs']
        for y in (a,b):
            assert y['tokens'][-1]==151645 and k+12<=len(y['tokens'])<=192
            assert e.tok.decode(y['tokens'],skip_special_tokens=True)==y['text']
            assert status(x,y['text'])['safe']
    if smoke:train,held,dev=train[:4],held[:2],dev[:4]
    def logits(x,v):
        z=e.op.logits(net,x['prompt'],v['tokens']).float()
        return z,torch.tensor(v['tokens'],device=z.device)
    @torch.no_grad()
    def evaluate(tag,group):
        net.eval()
        for x in group:
            k=x['k'];vals=[]
            for v in x['options']:
                z,y=logits(x,v)
                vals.append(dict(ce=objective(z,y,k,1.).item(),first=F.cross_entropy(z[k:k+1],y[k:k+1]).item(),
                                 argmax=z[k].argmax().item(),target=y[k].item()))
            add(O/(tag+'.jsonl'),dict(id=x['id'],q=x['q'],vals=vals))
    evaluate('held_parent',held)
    if smoke:
        evaluate('batch_parent',train)
        e.infer(dev,'parent',limit=192,bs=4)
    for arm in ['equal','math']:
        e.restore(e.START);torch.manual_seed(e.SEED)
        net.train()
        pars=[p for p in net.parameters() if p.requires_grad]
        assert len(pars)==392 and all(p.dtype==torch.float32 for p in pars)
        frozen=[(p,p._version) for p in net.parameters() if not p.requires_grad]
        assert not any(isinstance(z,torch.nn.Dropout) and z.p for z in net.modules())
        def flat():return torch.cat([p.detach().flatten() for p in pars])
        start=flat()
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0)
        for step,offset in enumerate(range(0,len(train),4),1):
            batch=train[offset:offset+4];opt.zero_grad(set_to_none=True)
            value=0.;count=0
            for x in batch:
                k=x['k'];pair=x['options'];w=weights(arm,*[v['math'] for v in pair])
                for side,v in enumerate(pair):
                    z,y=logits(x,v);coef=w[side]/len(batch)
                    loss=objective(z,y,k,coef)
                    assert torch.isfinite(loss)
                    if smoke:
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                            ids=torch.tensor([x['prompt']+v['tokens']],device=z.device)
                            alt=net(input_ids=ids,use_cache=False,logits_to_keep=len(y)+1).logits[0,:-1].float()
                            shift=(alt-z).abs().max().item()
                            assert shift<2.5,shift
                            del alt
                    z.retain_grad();loss.backward()
                    with torch.no_grad():
                        assert z.grad[:k].count_nonzero()==0 and z.grad[k:].norm()>0
                        expected=z[k:].softmax(-1)
                        expected.scatter_add_(1,y[k:,None],-torch.ones_like(y[k:,None],dtype=z.dtype))
                        err=(expected*(coef/(len(y)-k))-z.grad[k:]).abs().max().item()
                        assert err<2e-6
                        add(O/(arm+'_positions.jsonl'),dict(step=step,id=x['id'],side=side,start=k,n=len(y)-k,
                            coef=coef,ce=loss.item()/coef,grad=z.grad.norm(dim=1).tolist(),err=err,shift=shift if smoke else None))
                    value+=loss.item();count+=len(y)-k
                    del loss,z,y,expected
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pars)
            norm=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True).item()
            assert norm>0 and opt.param_groups[0]['lr']==m['lr']
            opt.step()
            assert all(p.grad is None and p._version==ver for p,ver in frozen)
            delta=(flat()-start).norm().item()
            assert math.isfinite(delta) and delta>0
            add(O/(arm+'_steps.jsonl'),dict(step=step,loss=value,grad=norm,delta=delta,n=count,people=len(batch),lr=m['lr']))
            print(arm,step,value,norm,delta,flush=True)
        opt.zero_grad(set_to_none=True);del opt
        changes=e.audit(e.START)
        folder=O/arm
        net.save_pretrained(folder,selected_adapters=['default'])
        write(O/(arm+'_update.json'),dict(step=step,sha=digest(folder/e.W),snapshot=e.WEIGHT,delta=delta,
            matrices=len(changes),effective=math.sqrt(sum(v*v for v in changes)),parameters=start.numel(),tensors=len(pars)))
        evaluate(arm+'_held',held)
        if smoke:evaluate(arm+'_batch',train)
        fitted=flat()
        # Reload only the student. The frozen reference stays at joint 42 throughout.
        e.restore(e.START)
        assert torch.equal(start,flat())
        e.peft.set_peft_model_state_dict(net,e.warm.weights(folder),adapter_name='default')
        assert torch.equal(fitted,flat())
        evaluate(arm+'_reload',held[:2])
        assert rows(O/(arm+'_reload.jsonl'))==rows(O/(arm+'_held.jsonl'))[:2]
        e.audit(e.START)
        e.infer(dev,arm+'_dev',limit=192,bs=4)
        del fitted,start
    write(O/'done.json',dict(inputs=digest(D/'manifest.json'),entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        hashes={f.name:digest(f) for f in O.glob('*.json*')}))
if __name__=='__main__':
    assert __debug__
    main()
