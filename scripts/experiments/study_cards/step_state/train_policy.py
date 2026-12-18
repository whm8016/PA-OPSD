"""V3 step-state extension. Executed through v3.py step-state on the offline training host."""
import hashlib,time,math,sys,gc,json
from pathlib import Path
import torch,peft,transformers
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
if __package__:
    from . import policy_gpu as policy
else:
    import policy_gpu as policy

MODS=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']

def cpu_state(net):
    return {k:p.detach().float().cpu().contiguous().clone() for k,p in sorted(peft.get_peft_model_state_dict(net).items())}

def sha_state(d):
    h=hashlib.sha256()
    for k,p in sorted(d.items()):
        h.update(k.encode());h.update(p.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()

def restore(net,state):
    check=peft.set_peft_model_state_dict(net,state,adapter_name='default')
    assert not check.unexpected_keys and not any('.lora_' in k for k in check.missing_keys)
    assert sha_state(cpu_state(net))==sha_state(state)

def delta(a,b):
    assert set(a)==set(b)
    changed=sum(not torch.equal(a[k],b[k]) for k in a)
    delta2=sum(float((a[k]-b[k]).double().square().sum()) for k in a)
    actual=0;norm2=0.
    for k in a:
        if 'lora_A.' not in k:continue
        key=k.replace('lora_A.','lora_B.')
        # ||B1 A1 - B0 A0||^2 via the trace identity at twice the adapter rank.
        x=torch.cat((b[key],-a[key]),dim=1).double()
        y=torch.cat((b[k],a[k]),dim=0).double()
        v=4.*float(((x.T@x)*(y@y.T)).sum())
        assert v>=-1e-9
        if v>1e-14:actual+=1
        norm2+=max(0.,v)
    assert changed>0 and delta2>0 and actual>0 and math.isfinite(norm2)
    return dict(changed=changed,L2=math.sqrt(delta2),products=actual,product_L2=math.sqrt(norm2))

def wrap(base,rank,seed):
    transformers.set_seed(seed)
    config=peft.LoraConfig(r=rank,lora_alpha=2*rank,lora_dropout=0.,target_modules=MODS,bias='none',task_type='CAUSAL_LM')
    net=peft.get_peft_model(base,config)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    net.enable_input_require_grads()
    net.eval()
    params=[(k,p) for k,p in net.named_parameters() if p.requires_grad]
    assert len(params)==392 and all('.lora_' in k and '.default.' in k and p.dtype==torch.float32 for k,p in params)
    assert not any(p.count_nonzero().item() for k,p in params if '.lora_B.' in k)
    return net,params

def teacher_id(net):
    return [(k,p._version,p.data_ptr()) for k,p in net.named_parameters() if '.lora_' not in k]

def read_z(net,tok,batch,sequences):
    pairs=[r['ids']+s[:2] for r,s in zip(batch,sequences,strict=True)]
    ids,mask,pos=policy.tensors(pairs,tok.pad_token_id)
    z=net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=3).logits.float()
    assert z.shape[:2]==(len(batch),3)
    # Last prompt position, first sampled token, second sampled token predict tokens 1, 2, 3.
    return torch.stack([z[:,j,list(domain)] for j,domain in enumerate(policy.SETS)],1)

def facts(r):
    return [15+int(t) for t in r['label']]

def direct(net,tok,v3,task,seq,weight,source='ce',teach='teacher',variant='aligned'):
    student=[t['student'] for t in task]
    gold=torch.tensor([facts(r) for r in task],device='cuda')-torch.tensor([16,15,15],device='cuda')
    zt=None;extra={}
    if source=='kl':
        net.eval()
        prefix=[facts(t) for t in task] if variant=='reset' else seq
        with v3.base_teacher_forward(net):
            zt=read_z(net,tok,[t[teach] for t in task],prefix)
        assert not zt.requires_grad
        extra=dict(variant=variant,teacher_prefix=[x[:2] for x in prefix],student_prefix=[x[:2] for x in seq])
        if variant in ('slotblank','slotnote'):
            assert teach==('note' if variant=='slotnote' else 'blank')
            use_slot=torch.tensor([x['forbid'] for x in task],device='cuda',dtype=torch.bool).any(-1,keepdim=True)
            assert not use_slot[:,0].any()
            with v3.base_teacher_forward(net):
                plain=read_z(net,tok,[t['teacher'] for t in task],prefix)
            assert not plain.requires_grad
            extra.update(unmodified=plain.tolist(),guided=zt.tolist(),selected=use_slot[:,:,0].tolist())
            zt=torch.where(use_slot,zt,plain)
            assert not zt.requires_grad
        elif variant=='hard':
            extra.update(discarded=zt.tolist())
            zt=torch.full_like(zt,-10000.).scatter_(-1,gold.unsqueeze(-1),0.)
        elif variant=='guard':
            forbidden=torch.tensor([x['forbid'] for x in task],device='cuda',dtype=torch.bool)
            assert not forbidden.all(-1).any() and not forbidden.gather(-1,gold.unsqueeze(-1)).any()
            extra.update(before=zt.tolist(),mask=forbidden.tolist())
            zt=zt.masked_fill(forbidden,-10000.)
    net.train()
    zs=read_z(net,tok,student,seq)
    assert zs.requires_grad
    zs.retain_grad()
    if source=='ce':
        loss=F.cross_entropy(zs.reshape(-1,3),gold.reshape(-1))
        target=F.one_hot(gold,num_classes=3).float()
    else:
        loss=v3.action_kl(zs,zt)
        target=zt.softmax(-1)
    assert torch.isfinite(loss) and weight>0
    (loss*weight).backward()
    expected=(zs.detach().softmax(-1)-target)*weight/(len(task)*3)
    grad=zs.grad.detach()
    err=(expected-grad).abs().max().item()
    assert err<2e-6 and torch.isfinite(grad).all()
    return dict(weight=weight,n=len(task)*3,loss=loss.item(),student=zs.detach().tolist(),
        teacher=zt.tolist() if zt is not None else None,teacher_grad=False,
        target=target.tolist(),grad=grad.tolist(),analytic_error=err,active=(grad.norm(dim=2)>0).sum(0).tolist(),
        l2=grad.norm(dim=(0,2)).tolist(),**extra)

def sample(net,tok,v3,task,rng,method):
    assert method in ('base','live')
    prompts=[t['student']['ids'] for t in task]
    net.eval()
    if method=='base':
        with v3.base_teacher_forward(net):
            tokens,trace=policy.decide(net,tok,prompts,sample=rng)
    else:tokens,trace=policy.decide(net,tok,prompts,sample=rng)
    return tokens.tolist(),trace.tolist()

def test_freeze(net,tok,v3,task):
    net.eval()
    with v3.base_teacher_forward(net):
        z=read_z(net,tok,[t['teacher'] for t in task],[facts(r) for r in task])
        assert not z.requires_grad
        return z.detach().cpu().contiguous()

def shift_check(net,tok,v3,task):
    # Recompute each next-token distribution from the exact unpadded prefix.
    out={}
    net.eval()
    for side in ('student','teacher'):
        with v3.base_teacher_forward(net):
            ans=[]
            for r in task:
                row=r[side]
                p=row['ids'];s=facts(r)
                joined=read_z(net,tok,[row],[s])[0]
                ref=[]
                for j,domain in enumerate(policy.SETS):
                    ids=torch.tensor([p+s[:j]],device='cuda')
                    x=net(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits[0,-1,list(domain)]
                    ref.append(x.float())
                rr=torch.stack(ref)
                ans.append(dict(i=r['i'],joint=joined.tolist(),isolated=rr.tolist(),delta=(joined-rr).abs().max().item(),
                                positions=[len(p)-1+j for j in range(3)]))
            out[side]=ans
            assert max(x['delta'] for x in ans)<1.
    return out

def train_arm(net,tok,v3,spec,tasks,check,params,folder,arm,start):
    folder.mkdir()
    restore(net,start)
    psi=teacher_id(net)
    seed=spec['rep'];B=spec['batch'];lr=spec['lr'];steps=len(tasks)//B
    lam,method=spec['arms'][arm]
    guide=spec.get('guide',{}).get(arm,'teacher')
    transformers.set_seed(seed)
    rng=torch.Generator(device='cuda').manual_seed(21757+seed)
    vectors=[p for k,p in params]
    t0=time.monotonic()
    optimizer=torch.optim.AdamW(vectors,lr=lr,weight_decay=0.,foreach=False,fused=False)
    optimizer.zero_grad(set_to_none=True)
    frozen=test_freeze(net,tok,v3,tasks[:B])
    for step in range(steps):
        part=tasks[B*step:B*(step+1)]
        labels=[facts(r) for r in part]
        row=dict(step=step+1,ids=[e['i'] for e in part],order=[e['order'] for e in part],label=labels,
           sl=[len(x['student']['ids']) for x in part],tl=[len(x[guide]['ids']) for x in part],guide=guide,
           lr=optimizer.param_groups[0]['lr'],source=method)
        optimizer.zero_grad(set_to_none=True)
        if lam<1:
            seq,trace=sample(net,tok,v3,part,rng,method)
            row.update(sample=seq,trace=trace)
        if lam>0:
            row['ce']=direct(net,tok,v3,part,labels,lam,'ce')
        if lam<1:
            row['kl']=direct(net,tok,v3,part,seq,1.-lam,'kl',guide,arm if arm in ('reset','guard','slotblank','slotnote','hard') else 'aligned')
        assert all(p.requires_grad and p.grad is not None for p in vectors)
        assert not any(p.grad is not None or p.requires_grad for k,p in net.named_parameters() if '.lora_' not in k)
        grad=torch.nn.utils.clip_grad_norm_(vectors,1.,error_if_nonfinite=True).item()
        assert grad>0 and math.isfinite(grad) and lr>0
        row['student_grad']=grad
        row['tensors']=int(sum(g>0 for g in torch.stack([p.grad.abs().amax() for p in vectors]).cpu().tolist()))
        optimizer.step()
        assert int(optimizer.state[vectors[0]]['step'].item())==step+1
        if step==0:row['after']=sha_state(cpu_state(net))
        row['seconds']=time.monotonic()-t0
        row['peak']=torch.cuda.max_memory_allocated()
        policy.append(folder/'steps.jsonl',row)
        if step==0 or (step+1)%6==0 or step==steps-1:
            print(arm,step+1,round(row['seconds'],1),round(grad,4),row['peak'],flush=True)
    end=cpu_state(net)
    diff=delta(start,end)
    after=test_freeze(net,tok,v3,tasks[:B])
    assert (after-frozen).abs().max().item()==0 and psi==teacher_id(net)
    net.eval()
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    dest=folder/'adapter_model.safetensors'
    save_file(end,str(dest))
    net.peft_config['default'].save_pretrained(str(folder))
    assert sha_state(load_file(str(dest)))==sha_state(end)
    result=dict(arm=arm,seed=seed,steps=steps,n=len(tasks),lr=lr,guide=guide,method=method,weight=lam,update=diff,
        first=sha_state(start),last=sha_state(end),model_hash=policy.digest(dest),teacher=frozen.tolist(),
        teacher_after=after.tolist(),base_versions_unchanged=psi==teacher_id(net),seconds=time.monotonic()-t0)
    policy.save(folder/'summary.json',result)
    policy.evaluate(net,tok,check,folder/'discover.jsonl')
    assert psi==teacher_id(net)
    return result

def main(argv,v3):
    assert len(argv)==1 and Path(v3.__file__).name=='v3.py'
    path=Path('result');path.mkdir()
    policy.save(path/'status.json',dict(status='running'))
    base,tok,spec=policy.initialize(path,Path(argv[0]))
    assert spec['mode'] in ('smoke','fit','evolve','evolve_smoke')
    tasks=[json.loads(s) for s in policy.read('tasks.jsonl').splitlines()]
    check=[json.loads(s) for s in policy.read('discover.jsonl').splitlines()]
    assert len(tasks)==spec['n'] and len(tasks)%spec['batch']==0 and len(check)==spec['discover']
    assert len(set(x['i'] for x in tasks))==len(tasks)
    for e in tasks:
        assert all(v in domain for v,domain in zip(facts(e),policy.SETS,strict=True))
        for k in set(['teacher','student']+list(spec.get('guide',{}).values())):
            r=e[k]
            assert tok.apply_chat_template(r['chat'],tokenize=True,add_generation_prompt=True)==r['ids']
            assert r['i']==e['i'] and r['order']==e['order']
            assert r['arm']==('public' if k=='student' else 'teacher')
    net,params=wrap(base,spec['rank'],spec['rep'])
    if spec['mode'].startswith('evolve'):
        assert policy.digest(spec['ancestor_file'])==spec['origin_sha']
        restore(net,load_file(spec['ancestor_file']))
    initial=cpu_state(net)
    if 'ancestor' in spec:assert spec['ancestor']==sha_state(initial)
    policy.save(path/'trainable.json',dict(keys={k:list(p.shape) for k,p in params},start=sha_state(initial),
        parameters=sum(p.numel() for _,p in params),script=policy.digest(v3.__file__),kl='KL(teacher||student)',
        position='last prompt + first two response positions',rank=spec['rank'],scale=2.,drop=0,precision='float32',optim='AdamW'))
    if spec['mode'].endswith('smoke'):
        policy.save(path/'shift.json',shift_check(net,tok,v3,tasks[:2]))
        if spec['mode']=='smoke':save_file(initial,str(path/'initial.safetensors'))
    if spec['mode']=='fit':
        save_file(initial,str(path/'initial.safetensors'))
    results={}
    for arm in spec['arms']:
        results[arm]=train_arm(net,tok,v3,spec,tasks,check,params,path/arm,arm,initial)
        gc.collect();torch.cuda.empty_cache()
    if 'off' in results and 'live' in results:
        a,b=[json.loads(policy.read(path/arm/'steps.jsonl').splitlines()[0]) for arm in ['live','off']]
        for key in ('sample','trace','ce','kl','student_grad','after'):assert a[key]==b[key],key
    policy.save(path/'done.json',dict(n=len(tasks),api=0,base=spec['base'],updates=sum(x['steps'] for x in results.values()),
         arms=results,peak=torch.cuda.max_memory_allocated()))
    policy.save(path/'status.json',dict(status='done'))
