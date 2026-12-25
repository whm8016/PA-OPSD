"""PA-OPSD V3, cycles.py tutor-steps. Full replies. No gold diagnosis or forced actions."""
from pathlib import Path
from contextlib import contextmanager,nullcontext
import sys,os,json,time,math,shutil
import torch
import torch.nn.functional as nnf

def full_logits(net,prompt,reply):
    """Return one causal row per supervised token, never p itself."""
    assert prompt and reply and len(prompt)+len(reply)<=4096
    dev=next(net.parameters()).device
    x=torch.tensor([prompt+reply[:-1]],device=dev)
    with torch.autocast(dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
        all_logits=net(input_ids=x,use_cache=False).logits
    assert all_logits.shape==(1,len(prompt)+len(reply)-1,net.config.vocab_size)
    return all_logits[0,len(prompt)-1:].float()

def check_grad(z,target,weight,kl):
    assert z.requires_grad and weight>0 and z.grad is not None
    with torch.no_grad():
        g=z.softmax(-1)
        if kl:
            assert not target.requires_grad
            g-=target.softmax(-1)
        else:g[torch.arange(len(z),device=z.device),target]-=1
        g*=weight/len(z)
        r=(g-z.grad).norm()/g.norm().clamp_min(1.e-10)
        norms=z.grad.norm(dim=-1)
        assert r<0.001 and torch.isfinite(norms).all() and norms.max()>0,(float(r),float(norms.max()))
        return dict(rel=float(r),norms=norms.tolist(),active=int((norms>0).sum()))

@contextmanager
def frozen(net):
    # Same switching contract as V3 fixed_teacher_forward. The shared reader
    # independently restores and checks the FP32 "snapshot" branch.
    import gpu_shared as gs
    assert net.active_adapter=='default'
    with torch.no_grad():
        try:
            net.eval()
            net.set_adapter('snapshot')
            net.requires_grad_(False)
            assert not any(p.requires_grad for p in net.parameters())
            yield
        finally:
            net.set_adapter('default')
            assert all(p.requires_grad for p in gs.parameters(net,'default').values())
            assert all(not p.requires_grad and p.grad is None for p in gs.parameters(net,'snapshot').values())

@contextmanager
def reference(net,mode,v3):
    assert mode in ('joint','base')
    net.eval()
    with (frozen(net) if mode=='joint' else v3.base_teacher_forward(net)):
        layers=[m for m in net.modules() if hasattr(m,'lora_A') and 'default' in m.lora_A]
        assert len(layers)==196 and all(bool(m.disable_adapters)==(mode=='base') for m in layers)
        assert not torch.is_grad_enabled() and not net.training
        yield
    assert net.active_adapter=='default' and all(not m.disable_adapters for m in layers)
    assert all(p.requires_grad==('.lora_' in k and '.default.' in k) for k,p in net.named_parameters())
def teacher(net,p,t,mode,v3):
    with reference(net,mode,v3):
        z=full_logits(net,p,t)
        assert not z.requires_grad and not net.training
    return z

def rollout(net,tok,prompts,seed,budget,static):
    import lib
    torch.manual_seed(seed)
    with frozen(net) if static else nullcontext():
        assert net.active_adapter==('snapshot' if static else 'default')
        # Existing sampler. "False" prevents disabling the selected adapter.
        values=lib.sample(net,tok,prompts,budget,False)
    assert len(values)==len(prompts) and net.active_adapter=='default'
    return values

def probe_shift(net,p,y):
    with torch.no_grad():
        net.eval()
        ours=full_logits(net,p,y)
        z=torch.tensor([p+y[:-1]],device=ours.device)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            direct=net(input_ids=z,use_cache=False).logits[0]
        t=z.new_tensor(y)
        ref=direct[len(p)-1:].float()
        proper=(ref-ours).abs().max().item()
        wrong=(direct[len(p)-2:-1].float()-ours).abs().max().item()
        nll=-ours.log_softmax(-1).gather(1,t[:,None])[:,0]
        assert proper==0 and wrong>1 and torch.allclose(nll,nnf.cross_entropy(ref,t,reduction='none'))
    return dict(shift_error=proper,negative=wrong,n=len(y),start=len(p)-1)

def do_step(net,tok,pin,cfg,batch,tag,arm,j,seed,opt,base_state,out,v3):
    import gpu_shared as gs
    opt.zero_grad(set_to_none=True)
    assert not any(p.grad is not None for p in net.parameters())
    static=arm in ('ce','fixed')
    a=1. if arm=='ce' else pin['ce']
    assert .0<a<=1.
    before=gs.signature(net)
    ids=[b['public']['ids'] for b in batch]
    drafts=rollout(net,tok,ids,seed,pin['cap'],static)
    assert gs.check_model(net,pin['snapshot'],base_state,True)
    # Direct supervision uses the same fixed drafts for detached diagnostics only.
    loss=0.;anchor=None
    for i,(x,y) in enumerate(zip(batch,drafts,strict=True)):
        p=x['public']['ids'];t=x['teachers'][arm]['ids'];demo=x['target']
        assert y and len(y)<=pin['cap'] and not set(y[:-1])&set(cfg['stops'])
        stats={}
        if j==1 and i==0:
            stats['ce']=probe_shift(net,p,demo);stats['draft']=probe_shift(net,p,y)
            with reference(net,pin['teacher_mode'],v3):stats['teacher']=probe_shift(net,t,y)
        scale=1/len(batch)
        net.train()
        z=full_logits(net,p,demo);z.retain_grad()
        target=torch.tensor(demo,device=z.device)
        ce=nnf.cross_entropy(z,target)
        (ce*(a*scale)).backward()
        cg=check_grad(z,target,a*scale,False)
        c=float(ce.detach())
        del z,ce,target
        # Isolate actual LoRA gradients on the leading example of each accumulation group.
        if i==0:
            ps=gs.parameters(net,'default')
            assert len(ps)==392 and all(v.grad is not None for v in ps.values())
            direct={k:v.grad.detach().clone() for k,v in ps.items()}
        ref=teacher(net,t,y,pin['teacher_mode'],v3)
        if i==0:
            assert all(torch.equal(p.grad,direct[k]) for k,p in ps.items())
        net.train()
        with torch.set_grad_enabled(a<1):
            q=full_logits(net,p,y)
            assert q.shape==ref.shape==(len(y),net.config.vocab_size)
            assert q.requires_grad==(a<1)
            kl=v3.action_kl(q,ref)
        if a<1:
            q.retain_grad()
            (kl*((1-a)*scale)).backward()
            kg=check_grad(q,ref,(1-a)*scale,True)
        else:
            assert not kl.requires_grad
            kg=None
        if i==0:
            with torch.no_grad():
                def dot(k,p):
                    x=direct[k];y=p.grad-x
                    return torch.stack(((x*x).sum(),(y*y).sum(),(x*y).sum()))
                vals=torch.stack([dot(k,v) for k,v in ps.items()]).double()
                m,n,b=vals.sum(0).tolist()
                assert m>0 and (n>0 if a<1 else n==0.)
                stats['decomp']=dict(ce=m**.5,kl=n**.5,cos=b/(m*n)**.5 if n else None,
                     ce_tensors=int((vals[:,0]>0).sum()),kl_tensors=int((vals[:,1]>0).sum()))
            del ps,direct
        d=float(kl.detach());item=c*a+(1-a)*d;loss+=scale*item
        with torch.no_grad():
            lp=lambda v:v.log_softmax(-1).gather(1,v.new_tensor(y,dtype=torch.long)[:,None])[:,0].tolist()
            record=dict(key=tag,step=j,idx=x['idx'],u=x['u'],q=x['q'],seed=seed,arm=arm,student=before,
                  generator=pin['snapshot'] if static else before,frozen=pin['snapshot'],teacher_mode=pin['teacher_mode'],prompt=p,teacher=t,
                  target=demo,tokens=y,ended=y[-1] in cfg['stops'],content=tok.decode(y,skip_special_tokens=True),
                  student_logp=lp(q),teacher_logp=lp(ref),a=a,ce=c,kl=d,loss=item,ce_grad=cg,kl_grad=kg,
                  offsets=[len(p)-1,len(t)-1],probes=stats)
            assert math.isfinite(item) and d>=-1.e-4
            gs.append(out/'rollouts.jsonl',record)
            if i==0:anchor=(p,t,y,q.detach().cpu(),ref.cpu())
        del q,kl,ref
    params=gs.parameters(net,'default')
    assert len(params)==392 and all(p.grad is not None for p in params.values())
    grads=torch.stack([v.grad.norm() for v in params.values()])
    by={name:float(val) for name,val in zip(params,grads.tolist(),strict=True)}
    norm=torch.nn.utils.clip_grad_norm_(list(params.values()),pin['clip'],error_if_nonfinite=True).item()
    assert norm>0 and opt.param_groups[0]['lr']==pin['lr']
    opt.step()
    assert all(int(opt.state[p]['step'].item())==j for p in params.values())
    after=gs.signature(net);assert after!=before
    p,t,y,old,teach=anchor
    check=teacher(net,t,y,pin['teacher_mode'],v3)
    assert torch.equal(check.cpu(),teach)
    with torch.no_grad():
        net.eval()
        drift=(full_logits(net,p,y).cpu()-old).abs().max().item()
    assert drift>0 and math.isfinite(drift)
    sha=gs.check_model(net,pin['snapshot'],base_state,True)
    gs.append(out/'steps.jsonl',dict(key=tag,step=j,seed=seed,arm=arm,before=before,after=after,
        teacher=sha,teacher_drift=0.,student_drift=drift,lr=opt.param_groups[0]['lr'],norm=norm,
        active=int((grads>0).sum()),grads=by,loss=loss,peak=torch.cuda.max_memory_allocated()))
    opt.zero_grad(set_to_none=True)
    print(tag,j,'loss',round(loss,4),'norm',round(norm,4),'change',drift,'time',round(time.time()),flush=True)

def short_read(net,tok,cfg,batch,label,out):
    import gpu_shared as gs
    from free_gpu import greedy
    net.eval()
    width=max(len(x['public']['ids']) for x in batch)
    data=[dict(prompts={'P':x['public']},prefix=[]) for x in batch]
    for x,reply in zip(batch,greedy(net,tok,cfg,data,'P',96,width,1.),strict=True):
        gs.append(out/'public_read.jsonl',dict(key=label,idx=x['idx'],prediction=x['prediction'],
                 prompt=x['public']['ids'],**reply))

def run(out,base,adapter,v3):
    import gpu_shared as gs
    from free_gpu import assign
    import lib
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    torch.use_deterministic_algorithms(True)
    net,tok,pin,cfg,static=gs.initialize(out,base,adapter,True)
    assert torch.are_deterministic_algorithms_enabled() and cfg['checkpoint'] and cfg['trainable']==20185088
    assert pin['entry']=='cycles.py tutor-steps' and pin['scope']=='tutor_steps'
    vv=Path(v3.__file__)
    assert gs.digest(vv)==pin['files']['v3.py'] and gs.digest(v3.core.__file__)==pin['files']['train.py']
    tasks=[json.loads(q) for q in Path('tasks.jsonl').read_text('utf8').splitlines()]
    lookup={x['idx']:x for x in tasks}
    assert len(lookup)==len(tasks)==pin['size']
    for x in tasks:
        assert x['target']==tok.encode(x['example'],add_special_tokens=False)+[tok.eos_token_id]
        assert set(x['teachers'])==set(pin['arms']) and len(x['target'])<=pin['cap']
        for v in [x['public'],*x['teachers'].values()]:
            assert tok.apply_chat_template(v['messages'],tokenize=True,add_generation_prompt=True)==v['ids']
            assert len(v['ids'])+pin['cap']<=4096
        assert all(t['messages'][1]['content'].startswith(x['public']['messages'][1]['content']+'\n') for t in x['teachers'].values())
    t=time.time();params=gs.parameters(net,'default')
    ends={};updates=0;initial={};opt=None
    for seed,schedule in pin['order'].items():
        for arm in pin['arms']:
            tag=arm+'_'+seed
            parent=pin['parents'][seed]
            with torch.no_grad():assign(net,parent,pin['snapshot'],adapter)
            gs.check_model(net,pin['snapshot'],static,True)
            assert gs.signature(net)==parent['weights']
            initial={k:p.detach().clone() for k,p in params.items()}
            opt=torch.optim.AdamW(list(params.values()),lr=pin['lr'],weight_decay=0.,foreach=False,fused=False)
            for j,row in enumerate(schedule,1):
                batch=[lookup[k] for k in row['ids']]
                assert len(batch)==pin['batch']
                if pin['mode']=='short' and j==1:short_read(net,tok,cfg,batch,tag+'_before',out)
                do_step(net,tok,pin,cfg,batch,tag,arm,j,row['draw'],opt,static,out,v3)
                updates+=1
            change=lib.delta(net,initial)
            assert change['l2']>0 and change['effective_l2']>0 and change['active_products']==196
            ends[tag]=dict(parent=parent['weights'],weights=gs.signature(net),trial=pin['stage'],key=tag,
               files=lib.save_model(net,out,tag,adapter),change=change,updates=len(schedule))
            if pin['mode']=='short':
                short_read(net,tok,cfg,[lookup[k] for k in schedule[0]['ids']],tag+'_after',out)
            gs.check_model(net,pin['snapshot'],static,True)
            del opt,initial
    assert updates==pin['planned_updates']
    gs.save(out/'done.json',dict(api=0,updates=updates,models=ends,teacher=gs.check_model(net,pin['snapshot'],static,True),
                teacher_mode=pin['teacher_mode'],seconds=time.time()-t,peak=torch.cuda.max_memory_allocated(),commit=v3.UPSTREAM_OPSD_COMMIT))
def main(argv,v3):
    # The signed flat payload provides all dependencies. No fallback to a different model.
    if __package__ or len(argv)!=2 or not Path('bind.json').is_file():
        raise RuntimeError('Launch through the verified offline cycles.py tutor-steps payload')
    import gpu_shared
    sys.argv=[sys.argv[0],*argv]
    gpu_shared.execute(lambda out,base,adapter:run(out,base,adapter,v3))
