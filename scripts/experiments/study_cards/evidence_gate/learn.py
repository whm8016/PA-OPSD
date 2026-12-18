"""Fit both arms from exactly the same weights. Standalone script shipped with engine."""
import math,sys
import torch
import torch.nn.functional as F

def objective(z,y,k,coef):
    assert len(z)==len(y) and 0<k<len(y)-1 and coef>0
    return (F.cross_entropy(z[k:k+1],y[k:k+1])+F.cross_entropy(z[k+1:],y[k+1:]))*(coef/2)

def main():
    import engine as e
    from task import read,rows,write,digest,add,status
    e.load()
    net=e.net;D=e.D;O=e.O
    smoke=sys.argv[1].startswith('smoke')
    m=read(D/'manifest.json')
    assert m['lr']==1e-5 and m['seed']==e.SEED==1216 and m['plan']==digest('plan.md')
    from task import split,H,q,date,facts
    from datetime import datetime
    train,dev=[rows(D/(tag+'.jsonl')) for tag in ('train','dev')]
    views={key:rows(D/(key+'.jsonl')) for key in m['views']}
    assert (len(train),len(dev))==(42,140) and all(len(v)==140 for v in views.values())
    assert len({r['id'].split('||')[0] for r in train+dev})==182
    assert not {x['q'] for x in train}&{x['q'] for x in dev}
    for x in dev+sum(views.values(),[]):
        assert e.op.ids(e.tok,x['public'])==x['prompt']
    assert m['arms']==['plain','paired'] and m['views']==['visible2','visible7','empty2','empty7']
    def arm_views(x,arm):
        a,b,c,d=x['options']
        assert c==d and not split(c)[1][H]
        return [a,b,dict(a,tokens=c['tokens']),dict(b,tokens=d['tokens'])] if arm=='plain' else [a,b,c,d]
    for x in train:
        for j,v in enumerate(x['options']):
            assert x['id']==v['id'] and v['prompt']==e.op.ids(e.tok,v['public']) and len(v['prompt'])+16<=32768
            cur,c,_=split(v)
            if j>=2:
                old=x['options'][j-2]
                assert (cur,split(v)[2])==split(old)[::2] and not c[H]
                assert e.tok.encode('小同学，我们先看题目',add_special_tokens=False)==v['tokens']
                continue
            right=v['right']
            assert q(cur)==v['q']==x['q'] and facts(v)[1]=={right}
            dt=lambda s:datetime.fromisoformat(date(s))
            t,=[s for s in c[H] if q(s)==right]
            gap=(dt(cur)-dt(t)).total_seconds()
            assert 0<gap<3600 if v['near'] else gap>=86400
            target='小同学，'+('刚才' if v['near'] else '之前')+'你在['+right+']'
            assert e.tok.encode(target,add_special_tokens=False)==v['tokens']
    if smoke:
        train,dev=train[:4],dev[:4]
        views={k:v[:4] for k,v in views.items()}
    def logits(v):
        z=e.op.logits(net,v['prompt'],v['tokens']).float()
        return z,torch.tensor(v['tokens'],device=z.device)
    @torch.no_grad()
    def evaluate(tag):
        net.eval()
        for x in train[:2]:
            for v in x['options']:
                z,y=logits(v)
                add(O/(tag+'.jsonl'),dict(id=x['id'],ce=objective(z,y,3,1.).item(),next=z[3].argmax().item()))
    evaluate('batch_parent')
    if smoke:e.infer(dev,'parent',limit=16,bs=4)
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
        for step,offset in enumerate(range(0,len(train),4),1):
            batch=train[offset:offset+4];opt.zero_grad(set_to_none=True)
            value=0.;count=0
            for x in batch:
                k=3
                for side,v in enumerate(arm_views(x,arm)):
                    which=side%2 if arm=='plain' else side
                    assert (v['prompt']==x['options'][which]['prompt'])
                    z,y=logits(v);coef=.25/len(batch)
                    loss=objective(z,y,k,coef)
                    assert torch.isfinite(loss)
                    if smoke:
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                            ids=torch.tensor([v['prompt']+v['tokens']],device=z.device)
                            alt=net(input_ids=ids,use_cache=False,logits_to_keep=len(y)+1).logits[0,:-1].float()
                            shift=(alt-z).abs().max().item()
                            assert shift<2.5,shift
                            del alt
                    z.retain_grad();loss.backward()
                    with torch.no_grad():
                        assert z.grad[:k].count_nonzero()==0 and z.grad[k:].norm()>0
                        expected=z[k:].softmax(-1)
                        expected.scatter_add_(1,y[k:,None],-torch.ones_like(y[k:,None],dtype=z.dtype))
                        expected[0]*=coef/2
                        expected[1:]*=coef/(2*(len(y)-k-1))
                        err=(expected-z.grad[k:]).abs().max().item()
                        assert err<2e-6
                        add(O/(arm+'_positions.jsonl'),dict(step=step,id=x['id'],side=side,which=which,target=v["tokens"],present=bool(split(v)[1][H]),first=z[k].argmax().item(),start=k,n=len(y)-k,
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
        e.infer(dev,arm+'_dev',limit=16,bs=4)
        data=[views[k][i] for i in range(len(dev)) for k in m['views']]
        assert all(x['id']==dev[i//4]['id'] and dev[i//4]['prediction']==x['prediction'] for i,x in enumerate(data))
        pilot=e.infer(data[:16],arm+'_pilot',limit=16,bs=8)
        if not smoke:
            trial=e.infer(data,arm+'_mix',limit=16,bs=8)
            assert trial[:16]==pilot
        else:trial=pilot
        for i in range(0,len(data),4):
            for off in (0,1):
                j=i+off
                if data[j]['prompt']==data[j+2]['prompt']:assert trial[j]==trial[j+2]
        assert all(p.grad is None for p in net.parameters())
        e.audit(e.START)
        del fitted,start
    write(O/'done.json',dict(api=0,inputs=digest(D/'manifest.json'),entry=digest(__file__),peak=torch.cuda.max_memory_allocated(),
        hashes={f.name:digest(f) for f in O.glob('*.json*')}))
if __name__=='__main__':
    assert __debug__
    main()
