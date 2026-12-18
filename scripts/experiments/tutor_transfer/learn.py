"""Transfer an exact peer hint. Ordinary per-pupil mean CE, no direct loss on the recipient's first sentence."""
from pathlib import Path
import sys,torch,math
import torch.nn.functional as F
import engine as e
from task import rows,read,write,add,digest,facts

def forward(xs,full=False):
    ps=[x['prompt']+x['prefix']+(x['step'] if full else x['step'][:-1]) for x in xs]
    ids,mask=e.pack(ps)
    width=max(len(x['step']) for x in xs)
    labels=torch.full((len(xs),width),-100,device=ids.device,dtype=torch.long)
    for j,x in enumerate(xs):labels[j,-len(x['step']):]=labels.new_tensor(x['step'])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        out=e.net(input_ids=ids,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),
                 logits_to_keep=width+int(full),use_cache=False).logits.float()
    return (out[:,:-1] if full else out),labels

def ce(z,y):
    return (F.cross_entropy(z.transpose(1,2),y,reduction='none').sum(1)/(y!=-100).sum(1)).mean()

def step(tag,xs,pars,opt,check):
    e.net.train()
    assert e.net.is_gradient_checkpointing
    assert all(m.p==0 for m in e.net.modules() if isinstance(m,torch.nn.Dropout))
    opt.zero_grad(set_to_none=True)
    z,y=forward(xs)
    valid=y.ne(-100)
    if check:
        with torch.no_grad():
            alt,labels=forward(xs,True)
            assert torch.equal(labels,y)
            shift=float((z-alt).abs()[valid].max())
            assert shift<2.5,shift
            del alt
    z.retain_grad()
    l=ce(z,y)
    l.backward()
    assert all(p.grad is None for p in e.net.parameters() if not p.requires_grad)
    with torch.no_grad():
        expected=z.softmax(-1)
        a,b=torch.where(valid)
        expected[a,b,y[a,b]]-=1
        expected*=valid[:,:,None]/(len(xs)*valid.sum(1)[:,None,None])
        error=float((z.grad-expected).abs().max())
        assert error<2e-6 and not z.grad[~valid].count_nonzero()
        del expected
    norm=float(torch.nn.utils.clip_grad_norm_(pars,1.0))
    assert norm>0 and math.isfinite(norm)
    opt.step()
    rec=dict(tag=tag,people=[x['i'] for x in xs],source=[x['donor'] for x in xs],labels=y.tolist(),
        token_count=int(valid.sum()),lr=opt.param_groups[0]['lr'],loss=float(l.detach()),norm=norm,error=error,
        grad=z.grad.norm(dim=-1).tolist())
    if check:
        with torch.no_grad():
            rec['shift']=shift
            rec['after']=float(ce(*forward(xs)))
    add(e.O/'steps.jsonl',rec)
    print('STEP',tag,rec['people'],rec['loss'],norm,flush=True)

def run():
    assert __debug__
    stage=sys.argv[1]
    m=read(e.D/'manifest.json')
    assert m['stage']==stage and m['parent']==e.WEIGHT
    e.load()
    train=rows(e.D/'train.jsonl');idx={r['i']:r for r in train}
    dev=rows(e.D/'dev.jsonl')
    assert all(x['prompt']==e.op.ids(e.tok,x['public']) for x in train+dev)
    assert len(train)==len(idx)==68 and len(dev)==140
    assert digest('../capture02/result/initial.jsonl')==m['initial']
    cap=rows('../capture02/result/initial.jsonl')
    orig={t['i']:v for t,v in zip(train,cap,strict=True)}
    assert all(orig[t['i']]['id']==t['id'] and orig[t['i']]['prompt']==t['prompt'] for t in train)
    write(e.O/'setup.json',dict(stage=stage,entry=digest(__file__),initial=m['initial'],arms=m['arms'],parent=e.WEIGHT))
    for arm in m['arms']:
        e.net.zero_grad(set_to_none=True)
        e.restore(e.START)
        pars=[p for n,p in e.net.named_parameters() if p.requires_grad]
        assert len(pars)==392 and all(v.dtype==torch.float32 for v in pars)
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.)
        loaded=0
        if m.get('prior'):
            prev=m['prior']
            folder=Path('..')/prev/'result'
            assert digest(folder/arm/e.W)==m['weight'] and digest(folder/'state.pt')==m['state']
            e.peft.set_peft_model_state_dict(e.net,e.warm.weights(folder/arm),adapter_name='default')
            e.audit(e.START)
            opt.load_state_dict(torch.load(folder/'state.pt',map_location='cpu',weights_only=True))
            loaded=m['steps']
            assert all(int(opt.state[p]['step'])==loaded for p in pars)
        start=torch.cat([p.detach().flatten() for p in pars])
        batches=read(e.D/(arm+'.json'))
        for j,xs in enumerate(batches):
            assert 1<=len(xs)<=4
            for x in xs:
                a=idx[x['i']];b=idx[x['donor']]
                assert a['role']!='confirm' and b['role']!='confirm' and a['id']!=b['id'] and facts(a)[0]==facts(b)[0]
                assert x['prompt']==a['prompt'] and x['step']==orig[x['donor']]['tokens'][x['a']:x['b']]
                assert e.tok.decode(x['step'])==x['hint']
                assert x['origin'] in ['capture02','phase01','phase02']
                src=Path('..')/x['origin']/'result'/('initial.jsonl' if x['origin']=='capture02' else 'next.jsonl')
                assert digest(src)==x['hash']
                r=next(t for t in rows(src) if t['id']==a['id'])
                assert r['prompt']==a['prompt'] and x['prefix']==r['tokens'][:len(x['prefix'])]
                assert e.tok.decode(x['prefix'])==x['sentence']
                assert x['reason'] in ['A','M','AM']
            step(arm,xs,pars,opt,j==0)
        count=loaded+len(batches)
        assert all(int(opt.state[p]['step'])==count for p in pars)
        end=torch.cat([p.detach().flatten() for p in pars])
        delta=float((end-start).norm())
        assert delta>0 and opt.param_groups[0]['lr']==m['lr']
        changes=e.audit(e.START)
        folder=e.O/arm
        e.net.save_pretrained(folder,selected_adapters=['default'])
        receipt=dict(count=count,loaded=loaded,lr=m['lr'],frozen=True,delta=delta,effective=math.sqrt(sum(v*v for v in changes)),sha=digest(folder/e.W))
        if m['kind']=='loop':
            torch.save(opt.state_dict(),e.O/'state.pt')
            receipt['state']=digest(e.O/'state.pt')
        write(e.O/(arm+'_receipt.json'),receipt)
        e.peft.set_peft_model_state_dict(e.net,e.warm.weights(folder),adapter_name='default')
        assert torch.equal(torch.cat([p.detach().flatten() for p in pars]),end)
        del end,start,opt
        if m['kind']=='loop':
            e.infer([t for t in train if t['i'] in m['learners']],'next',limit=192,bs=16)
        elif m['kind']=='smoke':
            e.infer([t for t in train if t['i'] in {x['i'] for x in batches[0]}],'short_train',limit=192,bs=16)
            e.infer(dev[:16],'short_dev',limit=192,bs=16)
        elif m['kind']=='end':
            # Same batches as capture. Confirmation pupils are read only after all updates.
            e.infer(train,arm+'_train',limit=192,bs=16)
            e.infer(dev,arm+'_dev',limit=192,bs=16)
        else:raise ValueError(m['kind'])
        e.audit(e.START)
    write(e.O/'done.json',dict(peak=torch.cuda.max_memory_allocated(),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
