"""Same full targets in all arms. Only the allocation to history and hint can change."""
import engine as e
import learn
import torch,sys,math
import torch.nn.functional as F
from task import add,read,rows,digest,write,status,Path
def weights(labels,examples):
    valid=labels.ne(-100)
    pos=valid.cumsum(1);n=valid.sum(1,keepdim=True)
    split=labels.new_tensor([t['boundary'] for t in examples])[:,None]
    assert ((split>0)&(split<n)).all()
    ratio=torch.tensor([t['mass'] for t in examples],device=labels.device,dtype=torch.float)[:,None]
    assert ((ratio>0)&(ratio<1)).all()
    w=torch.where(pos<=split,ratio/split,(1-ratio)/(n-split))*valid
    assert torch.allclose(w.sum(1),torch.ones_like(ratio[:,0]))
    return w/len(examples)
def terms(z,y):
    return F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten(),reduction='none').reshape_as(y)
def update(tag,j,xs,opt,pars):
    e.net.train();opt.zero_grad(set_to_none=True)
    assert e.net.is_gradient_checkpointing and all(m.p==0 for m in e.net.modules() if isinstance(m,torch.nn.Dropout))
    z,y=learn.forward(xs);w=weights(y,xs);valid=y.ne(-100)
    if j==0:
        with torch.no_grad():
            alt,lab=learn.forward(xs,True)
            assert torch.equal(y,lab)
            shift=float((z-alt).abs()[valid].max())
            assert shift<2.5,shift
            del alt
    z.retain_grad()
    if j==0:
        tmp=z.detach().requires_grad_()
        old=F.cross_entropy(tmp.transpose(1,2),y,reduction='none')
        oldg,=torch.autograd.grad((old*w).sum(),tmp)
        with torch.no_grad():
            legacy=dict(diff=float((old-terms(tmp,y)).abs().max()),legacy_loss=float((old*w).sum()))
        del tmp,old
    loss=(terms(z,y)*w).sum()
    loss.backward()
    assert all(p.grad is None for p in e.net.parameters() if not p.requires_grad)
    with torch.no_grad():
        pred=z.softmax(-1)
        a,b=torch.where(valid)
        pred[a,b,y[a,b]]-=1
        pred*=w[:,:,None]
        err=float((z.grad-pred).abs().max())
        if j==0:
            legacy.update(old_error=float((oldg-pred).abs().max()),error=err)
            del oldg
            add(e.O/'numeric.jsonl',dict(tag=tag,**legacy))
            print('NUMERIC',legacy,flush=True)
        assert err<2e-6,err
        assert not z.grad[~valid].count_nonzero()
        gn=z.grad.norm(dim=-1)
        part=[]
        for t,g in zip(xs,gn):
            g=g[-len(t['step']):];u=t['boundary']
            part.append([float(g[:u].norm()),float(g[u:].norm())])
            assert min(part[-1])>0
        del pred
    norm=float(torch.nn.utils.clip_grad_norm_(pars,1.))
    assert norm>0 and math.isfinite(norm)
    opt.step()
    rec=dict(tag=tag,j=j,ids=[x['i'] for x in xs],loss=float(loss.detach()),labels=y.tolist(),err=err,gn=gn.tolist(),
        part=part,lr=opt.param_groups[0]['lr'],norm=norm,weights=w.tolist(),tokens=int(valid.sum()))
    del loss,z
    if not j:
        with torch.no_grad():
            new,lab=learn.forward(xs)
            rec.update(shift=shift,after=float((terms(new,lab)*w).sum()))
    add(e.O/'steps.jsonl',rec);print('STEP',tag,j,rec['ids'],rec['loss'],norm,flush=True)
@torch.no_grad()
def feedback(ts,tag):
    e.net.eval()
    e.infer(ts,tag+'_F',192,12)
    for kind in ['B','E']:
        for start in range(0,len(ts),12):
            group=ts[start:start+12]
            pre=[t[kind] for t in group]
            x,mask=e.pack([t['prompt']+p for t,p in zip(group,pre)])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                result=e.net.generate(x,attention_mask=mask,max_new_tokens=192-min(map(len,pre)),do_sample=False,
                       pad_token_id=e.tok.eos_token_id,use_cache=True)
            stops=e.net.generation_config.eos_token_id
            stops={stops} if isinstance(stops,int) else set(stops or [e.tok.eos_token_id])
            for t,p,s in zip(group,pre,result[:,x.shape[1]:].tolist(),strict=True):
                s=s[:192-len(p)]
                s=s[:next((j+1 for j,v in enumerate(s) if v in stops),len(s))]
                y=e.tok.decode(p+s,skip_special_tokens=True)
                row=dict(id=t['id'],prediction=t['prediction'],prompt=t['prompt'],tokens=p+s,content=y,
                         prefix=p,suffix=s,**status(t,y))
                add(e.O/(tag+'_'+kind+'.jsonl'),row)
            print('READ',tag,kind,start+len(group),flush=True)
def run():
    stage=sys.argv[1];m=read(e.D/'manifest.json')
    assert __debug__ and stage==m['stage'] and m['seed']==1216 and m['parent']==e.WEIGHT and digest('plan.md')==m['plan']
    for f,h in m['files'].items():assert digest(e.D/f)==h
    for f,h in m['code'].items():assert digest(f)==h
    e.load()
    ts=rows(e.D/'train.jsonl');dev=rows(e.D/'dev.jsonl')
    assert len(ts)==len({t['id'] for t in ts})==24 and len(dev)==140
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in ts+dev)
    assert not set(x['id'].split('||')[0] for x in ts)&set(x['id'].split('||')[0] for x in dev)
    for t in ts:
        assert e.tok.decode(t['E'])==t['history'] and e.tok.decode(t['B'])==t['bare']
        assert t['E']==t['step'][:t['boundary']] and t['step'][-1]==151645==e.tok.eos_token_id
        assert e.tok.decode(t['step'][:-1])==t['history']+t['hint'] and t['prefix']==[]
    idx={x['i']:x for x in ts}
    write(e.O/'setup.json',dict(entry=digest(__file__),batch=2,feedback=12,dev=16,seed=1216,grad_acc=1,arms=m['arms'],kind=m['kind']))
    if m['kind']=='read':
        e.restore(e.START)
        replay=rows(e.D/'replay.jsonl');raw=e.infer(replay,'replay',192,12)
        assert all(t['expected']==x['tokens'] for t,x in zip(replay,raw,strict=True))
        feedback(ts,'parent')
        e.audit(e.START,True)
    for arm,desc in m['arms'].items():
        e.net.zero_grad(set_to_none=True);e.restore(e.START)
        pars=[p for n,p in e.net.named_parameters() if p.requires_grad]
        assert len(pars)==392 and all(p.dtype==torch.float32 for p in pars)
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.)
        prior=desc.get('prior');loaded=0
        if prior:
            folder=Path('..')/prior['stage']/'result';tag=prior['name']
            source=folder/tag;state=folder/(tag+'.pt')
            assert digest(source/e.W)==prior['sha'] and digest(state)==prior['state']
            e.peft.set_peft_model_state_dict(e.net,e.warm.weights(source),adapter_name='default')
            e.audit(e.START)
            opt.load_state_dict(torch.load(state,map_location='cpu',weights_only=True))
            loaded=prior['count']
            assert all(int(opt.state[p]['step'])==loaded for p in pars)
        before=torch.cat([p.detach().flatten() for p in pars])
        batches=desc['batches']
        assert len(batches)==(1 if m['kind']=='short' else 12)
        for j,pair in enumerate(batches):
            assert len(pair)==2
            xs=[dict(idx[v['i']],mass=v['mass']) for v in pair]
            update(arm,j,xs,opt,pars)
        count=loaded+len(batches)
        assert all(int(opt.state[p]['step'])==count for p in pars)
        opt.zero_grad(set_to_none=True)
        end=torch.cat([p.detach().flatten() for p in pars])
        diff=float((end-before).norm());assert diff>0 and opt.param_groups[0]['lr']==m['lr']
        changes=e.audit(e.START)
        dest=e.O/arm
        e.net.save_pretrained(dest,selected_adapters=['default'])
        state=e.O/(arm+'.pt')
        torch.save(opt.state_dict(),state)
        write(e.O/(arm+'_receipt.json'),dict(name=arm,stage=stage,count=count,loaded=loaded,lr=m['lr'],frozen=True,delta=diff,
              effective=math.sqrt(sum(v*v for v in changes)),sha=digest(dest/e.W),state=digest(state)))
        e.peft.set_peft_model_state_dict(e.net,e.warm.weights(dest),adapter_name='default')
        assert torch.equal(torch.cat([p.detach().flatten() for p in pars]),end)
        del end,before,opt
        torch.cuda.empty_cache()
        if desc['feedback']:feedback(ts,arm)
        e.infer(dev[:m['dev_n']],arm+'_dev',192,16)
        e.audit(e.START)
    write(e.O/'done.json',dict(peak=torch.cuda.max_memory_allocated(),entry=digest(__file__),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
