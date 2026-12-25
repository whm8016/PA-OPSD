"""Through v3.py equation-review only. Reversible, frozen-base teacher calls.
All draft IDs are genuine outputs of the original public policy. Only the review
turn is on-policy. No decoder restrictions or logit edits are used.
"""
import json,math,time,traceback
from pathlib import Path
import torch

def grad_info(vs,old=None):
    g=[p.grad.detach() for p in vs]
    sizes=torch.stack([torch.linalg.vector_norm(t if old is None else t-b)
                for t,b in zip(g,old if old is not None else g,strict=True)])
    total=float(sizes.norm())
    assert math.isfinite(total)
    return dict(norm=total,nonzero=int(sizes.count_nonzero()))

def wrapped_forward(net,tok,v3,prompts,targets):
    net.eval()
    with v3.base_teacher_forward(net):
        assert not torch.is_grad_enabled()
        teacher,_,_=fr.forward(net,tok,prompts,targets)
    assert not teacher.requires_grad
    return teacher

def logit_hash(t):
    import hashlib
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()

def anchor(net,tok,v3,examples):
    a=[fr.review(t,t['draft'],'M') for t in examples]
    b=[fr.review(t,t['draft'],'P') for t in examples]
    g=[t['gold'] for t in examples]
    base=wrapped_forward(net,tok,v3,a,g)
    net.eval()
    with torch.no_grad():
        stud,_,_=fr.forward(net,tok,b,g)
    return dict(teacher=logit_hash(base),student=logit_hash(stud))

def rollout(net,tok,v3,arm,p,seed):
    torch.manual_seed(seed)
    net.eval()
    if arm=='fixed':
        with v3.base_teacher_forward(net):return fr.draft(net,tok,p,True)
    return fr.draft(net,tok,p,True)

@torch.no_grad()
def causal_check(net,tok,p,g):
    """Same shape, different future. Check the full distribution at supervised positions."""
    net.eval()
    kw,ids,mask=fr.pack(p,g,tok.pad_token_id)
    width=kw['input_ids'].size(1)
    end=kw['logits_to_keep']
    base=net(**kw).logits.float()
    checks=[]
    for j in sorted({0,len(g[0])//2,len(g[0])-1}):
        col=end-len(g[0])+j
        pos=width-len(g[0])+j
        assert ids[0,col].item()==g[0][j] and mask[0,col]
        assert kw['input_ids'][0,:pos+1].tolist()[-(len(p[0])+j):]==p[0]+g[0][:j]
        def mutate(start):
            alt=kw['input_ids'].clone()
            alt[0,start:]=(alt[0,start:]+903)%151640
            z=net(**dict(kw,input_ids=alt)).logits.float()
            return (z[0,col]-base[0,col]).abs().amax().item()
        fut=mutate(pos+1)
        seen=mutate(pos)
        assert fut==0 and seen>0
        checks.append(dict(j=j,token=g[0][j],position=pos,col=col,width=width,
                           future=fut,visible=seen))
    return checks

def one(net,tok,v3,arm,vs,opt,group,j,S,teacher,trace):
    opt.zero_grad(set_to_none=True)
    p=[fr.review(t,t['draft']) for t in group]
    q=[fr.review(t,t['draft'],teacher) for t in group]
    g=[t['gold'] for t in group]
    weight=1 if arm=='ce' else S['ce']
    info=dict(step=j,arm=arm,teacher=teacher,i=[t['i'] for t in group],
              public=p,privileged=q if weight<1 else [],lr=opt.param_groups[0]['lr'])
    if trace and j==2:
        with torch.no_grad():
            bare=wrapped_forward(net,tok,v3,p,g)
            active,_,_=fr.forward(net,tok,p,g)
            info['active_difference']=float((active-bare).abs().max())
            assert info['active_difference']>0
            del bare,active
    if j==1:info['causal_ce']=causal_check(net,tok,p,g)
    if weight<1:
        info['seed']=S['trial']*10000+j
        sampled=rollout(net,tok,v3,arm,p,info['seed'])
        info.update(rollout=sampled,text=[fr.decode(tok,k) for k in sampled])
        if j==1:
            info['causal_kl']=causal_check(net,tok,p,sampled)
            with v3.base_teacher_forward(net):
                info['causal_teacher']=causal_check(net,tok,q,sampled)
    net.train()
    z,t,m=fr.forward(net,tok,p,g)
    info['ce']=objective.direct(z,t,m,weight,trace=trace)
    del z,t,m
    info['ce_grad']=grad_info(vs)
    if weight<1:
        old=[v.grad.detach().clone() for v in vs]
        target=wrapped_forward(net,tok,v3,q,sampled)
        net.train()
        z,t,m=fr.forward(net,tok,p,sampled)
        info['kl']=objective.direct(z,t,m,1-weight,teacher=target,trace=trace)
        info['kl_grad']=grad_info(vs,old)
        a,b=info['ce_grad']['norm'],info['kl_grad']['norm']
        if a*b>1.e-10:
            info['cosine']=float(torch.stack([(v.grad-o).flatten().dot(o.flatten()) for v,o in zip(vs,old)]).sum())/(a*b)
        del target,old,z,t,m
    assert all(v.grad is not None and v.requires_grad for v in vs)
    assert all(v.grad is None and not v.requires_grad for k,v in net.named_parameters() if '.lora_' not in k)
    info['grad']=grad_info(vs)
    norm=torch.nn.utils.clip_grad_norm_(vs,1.,error_if_nonfinite=True)
    assert abs(float(norm)-info['grad']['norm'])<1.e-4*max(float(norm),1) and float(norm)>0
    opt.step()
    assert int(opt.state[vs[0]]['step'])==j and int(opt.state[vs[-1]]['step'])==j
    if j==1 or trace:info['after']=tp.sha_state(tp.cpu_state(net))
    return info

def run_arm(net,params,tok,v3,S,trn,out,arm,init,ref):
    vs=[v for k,v in params]
    tp.restore(net,init)
    ident=tp.teacher_id(net)
    opt=torch.optim.AdamW(vs,lr=S['lr'],weight_decay=0.,foreach=False,fused=False)
    check=trn[:2]
    start=anchor(net,tok,v3,check)
    assert start==ref
    t0=time.monotonic()
    B=S['batch']
    teacher=S['arms'][arm]
    for step,i in enumerate(range(0,len(trn),B),1):
        row=one(net,tok,v3,arm,vs,opt,trn[i:i+B],step,S,teacher,S['mode']=='update_smoke')
        row['seconds']=time.monotonic()-t0
        row['peak']=torch.cuda.max_memory_allocated()
        fr.pg.append(out/'updates.jsonl',row)
        if step==1 or step%5==0 or i+B>=len(trn):
            print(arm,step,len(trn),round(row['seconds'],1),round(row['grad']['norm'],4),row['peak'],flush=True)
    sec=time.monotonic()-t0
    opt.zero_grad(set_to_none=True)
    del opt
    end=tp.cpu_state(net)
    change=tp.delta(init,end)
    blob=out/(arm+'.safetensors')
    tp.save_file(end,str(blob))
    final=anchor(net,tok,v3,check)
    assert final['teacher']==start['teacher'] and final['student']!=start['student'] and ident==tp.teacher_id(net)
    tp.restore(net,init)
    tp.restore(net,tp.load_file(str(blob)))
    assert final==anchor(net,tok,v3,check)
    # Greedy readout with just the public message and the actual trajectory.
    # Training-only cases for the short full path and experience discovery.
    k=S['show']
    for i in range(0,k,B):
        group=trn[i:min(k,i+B)]
        p=[fr.review(t,t['draft']) for t in group]
        reviewed=fr.draft(net,tok,p)
        for t,h,x in zip(group,p,reviewed):
            fr.pg.append(out/'samples.jsonl',dict(i=t['i'],q=t['q'],arm=arm,head=h,
                    tokens=x,text=fr.decode(tok,x)))
    assert ident==tp.teacher_id(net)
    return dict(steps=step,seconds=sec,hash=tp.sha_state(end),file=fr.digest(blob),
                delta=change,before=start,after=final,reloaded=True,frozen=True)

def serve(out,base,tok,S,v3):
    tasks=[json.loads(x) for x in fr.read('tasks.jsonl').splitlines()]
    assert S['n']==len(tasks) and S['n'] in (8,119) and S['batch']==4
    assert S['mode'] in ('update_smoke','first','second') and 0<S['ce']<1 and S['rank']==4
    for t in tasks:
        fr.render_check(tok,t)
        assert t['s']=='fit' and t['gold'][-1]==151645 and 0<len(t['draft'])<=36
        assert len(fr.review(t,t['draft'],'M'))+36<960
    net,params=tp.wrap(base,S['rank'],S['trial'])
    if S['parent'] is not None:
        assert S['mode'] in ('second','update_smoke')
        tp.restore(net,tp.load_file('parent.safetensors'))
    init=tp.cpu_state(net)
    if S['parent'] is not None:assert tp.sha_state(init)==S['parent']
    cfg=fr.load(out/'config.json')
    del cfg['tokens']
    cfg.update(vocabulary=net.config.vocab_size,eos=151645,rank=S['rank'],
               parameters=sum(x.numel() for k,x in params),modules=tp.MODS,trainable=[k for k,v in params],
               entry='v3.py equation-review',teacher='frozen base, PEFT disabled',trial=S['trial'])
    fr.save(out/'config.json',cfg)
    ref=anchor(net,tok,v3,tasks[:2])
    ident=tp.teacher_id(net)
    audit=[]
    for k in ['P','M']:
        t=tasks[0]
        net.eval()
        with v3.base_teacher_forward(net):
            audit.append(dict(view=k,shift=fr.shifts(net,tok,fr.review(t,t['draft'],k),t['gold'])))
    if S['mode']=='update_smoke':tp.save_file(init,str(out/'init.safetensors'))
    arms={}
    for arm in S['arms']:
        arms[arm]=run_arm(net,params,tok,v3,S,tasks,out,arm,init,ref)
    assert ident==tp.teacher_id(net)
    fr.save(out/'done.json',dict(api=0,base=S['base'],arms=arms,init=tp.sha_state(init),
               frozen=True,shifts=audit,peak=torch.cuda.max_memory_allocated()))

def main(argv,v3):
    global tp,fr,objective
    if __package__:
        raise RuntimeError('Use the pinned, flat offline payload launched through v3.py equation-review.')
    import train_policy as tp
    import probe_gpu as fr
    import objective
    assert len(argv)==1 and __debug__
    out=Path('result');out.mkdir()
    fr.save(out/'status.json',dict(status='running'))
    try:
        model,tok,spec=fr.pg.initialize(out,Path(argv[0]))
        serve(out,model,tok,spec,v3)
        fr.save(out/'status.json',dict(status='done'))
    except BaseException:
        fr.save(out/'status.json',dict(status='failed',error=traceback.format_exc()))
        raise
