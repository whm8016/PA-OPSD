"""Matched 7B update on old rollout mistakes with or without preservation CE."""
import math,sys
import torch
import torch.nn.functional as F
from objective import span_loss
from pivot_loss import gradient

def main():
    import engine as e
    from task import read,rows,write,digest,add,status
    e.load()
    net=e.net;D=e.D;O=e.O
    smoke=sys.argv[1].startswith('smoke')
    m=read(D/'manifest.json')
    assert m['lr']==1e-5 and m['seed']==e.SEED==1216 and m['plan']==digest('plan.md')
    from task import facts
    for f,h in m['loss'].items():assert digest(f)==h
    rep,keep,dev=[rows(D/(k+'.jsonl')) for k in ('repair','keep','dev')]
    assert (len(rep),len(keep),len(dev))==(16,16,140)
    assert len({x['id'].split('||')[0] for x in rep+keep+dev})==172
    assert not {x['q'] for x in rep+keep}&{x['q'] for x in dev}
    assert m['arms']==['repair','preserve'] and m['init']==e.WEIGHT
    for x in rep+keep+dev:
        assert e.op.ids(e.tok,x['public'])==x['prompt'] and facts(x)[0]==x['q']
        if 'context' in x:
            assert len(x['prompt']+x['context']+x['tokens'])<32768
            assert (x['task']=='repair')==('bad' in x)
            if 'bad' in x:assert x['tokens'][0]!=x['bad']
    if smoke:rep,keep,dev=rep[:4],keep[:4],dev[:16]
    train=rep+keep
    def logits(x):
        z=e.op.logits(net,x['prompt']+x['context'],x['tokens']).float()
        return z,torch.tensor(x['tokens'],device=z.device)
    @torch.no_grad()
    def evaluate(tag):
        net.eval()
        for x in train:
            z,y=logits(x)
            k=0
            add(O/(tag+'.jsonl'),dict(id=x['id'],q=x['q'],k=k,ce=F.cross_entropy(z,y).item(),
                margin=(z[k,y[k]]-z[k,x['bad']]).item() if 'bad' in x else None,top=z[k].argmax().item(),target=y[k].item()))
    evaluate('batch_parent')
    if smoke:e.infer(dev,'parent',limit=192,bs=16)
    else:e.infer(train,'parent_free',limit=192,bs=16)
    for arm in m['arms']:
        e.restore(e.START);torch.manual_seed(e.SEED)
        net.train()
        pars=[p for p in net.parameters() if p.requires_grad]
        assert len(pars)==392 and all(p.dtype==torch.float32 for p in pars)
        frozen=[(p,p._version) for p in net.parameters() if not p.requires_grad]
        assert not any(isinstance(z,torch.nn.Dropout) and z.p for z in net.modules())
        def flat():return torch.cat([p.detach().flatten() for p in pars])
        start=flat()
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0)
        for step,offset in enumerate(range(0,len(rep),4),1):
            batch=rep[offset:offset+4]+keep[offset:offset+4];opt.zero_grad(set_to_none=True)
            value=0.;count=0
            for x in batch:
                z,y=logits(x)
                k,bad=0,x.get('bad')
                w=int(arm=='preserve')
                loss=span_loss(z,x,w)
                assert torch.isfinite(loss)
                shift=None
                if smoke:
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                        ids=torch.tensor([x['prompt']+x['context']+x['tokens']],device=z.device)
                        alt=net(input_ids=ids,use_cache=False,logits_to_keep=len(y)+1).logits[0,:-1].float()
                        shift=(alt-z).abs().max().item()
                        assert shift<2.5,shift
                        del alt
                z.retain_grad()
                loss.backward()
                with torch.no_grad():
                    if bad is not None:
                        expected=gradient(z,y,k,bad,True)/4
                    else:
                        expected=z.softmax(-1)
                        expected[torch.arange(len(y),device=z.device),y]-=1
                        expected*=w/(4*len(y))
                    err=(expected-z.grad).abs().max().item()
                    assert err<2e-6 and bool(z.grad.norm()>0)==(w>0 or bad is not None)
                    add(O/(arm+'_positions.jsonl'),dict(step=step,id=x['id'],task=x['task'],bad=bad,target=x['tokens'],
                        start=len(x['prompt']+x['context'])-1,loss=loss.item(),grad=z.grad.norm(dim=1).tolist(),err=err,shift=shift,
                        positive=z.grad[k,y[k]].item(),negative=z.grad[k,bad].item() if bad is not None else None))
                value+=loss.item();count+=len(y)
                del loss,z,y,expected
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pars)
            norm=torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True).item()
            assert norm>0 and opt.param_groups[0]['lr']==m['lr']
            clipped=torch.stack([p.grad.norm() for p in pars]).norm().item()
            assert 0<clipped<=1.00001
            opt.step()
            assert all(p.grad is None and p._version==ver for p,ver in frozen)
            delta=(flat()-start).norm().item()
            assert math.isfinite(delta) and delta>0
            add(O/(arm+'_steps.jsonl'),dict(step=step,loss=value,grad=norm,clipped=clipped,delta=delta,n=count,people=len(batch),lr=m['lr']))
            print(arm,step,value,norm,delta,flush=True)
        opt.zero_grad(set_to_none=True);del opt
        changes=e.audit(e.START)
        folder=O/arm
        net.save_pretrained(folder,selected_adapters=['default'])
        write(O/(arm+'_update.json'),dict(step=step,sha=digest(folder/e.W),snapshot=e.WEIGHT,delta=delta,
            matrices=len(changes),effective=math.sqrt(sum(v*v for v in changes)),parameters=start.numel(),tensors=len(pars)))
        evaluate(arm+'_batch')
        fitted=flat()
        # Reload only the student. The frozen reference stays at joint 42 throughout.
        e.restore(e.START)
        assert torch.equal(start,flat())
        e.peft.set_peft_model_state_dict(net,e.warm.weights(folder),adapter_name='default')
        assert torch.equal(fitted,flat())
        evaluate(arm+'_reload')
        assert rows(O/(arm+'_reload.jsonl'))==rows(O/(arm+'_batch.jsonl'))
        e.audit(e.START)
        if not smoke:e.infer(train,arm+'_free',limit=192,bs=16)
        e.infer(dev,arm+'_dev',limit=192,bs=16)
        assert all(p.grad is None for p in net.parameters())
        e.audit(e.START)
        del fitted,start
    write(O/'done.json',dict(api=0,inputs=digest(D/'manifest.json'),entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        hashes={f.name:digest(f) for f in O.glob('*.json*')}))
if __name__=='__main__':
    assert __debug__
    main()
