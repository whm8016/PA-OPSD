"""On-policy 7B student and a frozen adapter with reviewed private feedback."""
import engine as e
from task import read,rows,write,add,digest,Path
import sys,torch,time,math
from objective import move,step_loss

@torch.no_grad()
def rollout(batch,limit):
    e.net.eval()
    ps=[x['prompt'] for x in batch]
    x,mask=e.pack(ps)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        ys=e.net.generate(x,attention_mask=mask,max_new_tokens=limit,do_sample=False,pad_token_id=e.tok.eos_token_id,use_cache=True)
    stops=e.net.generation_config.eos_token_id
    ends=set([stops]) if isinstance(stops,int) else set(stops or [e.tok.eos_token_id])
    result=[]
    for y in ys[:,x.shape[1]:].tolist():
        r=y[:next((j+1 for j,k in enumerate(y) if k in ends),len(y))]
        assert 1<=len(r)<=limit
        result.append(r)
    return result

def update(opt,pars,batch,tag,step,frozen):
    ids=rollout(batch,160)
    opt.zero_grad(set_to_none=True)
    assert len(batch)==len(ids)==2 and e.net.is_gradient_checkpointing
    torch.use_deterministic_algorithms(True)
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            for t,r,prior in zip(batch,ids,frozen,strict=True):
                p=t['prompt'];tp=t['private']
                assert p==e.op.ids(e.tok,t['public']) and tp==e.op.ids(e.tok,t['teacher']) and p!=tp
                ref=r if tag=='live' else prior
                if step==0:assert r==prior
                draft=e.tok.decode(ref,skip_special_tokens=True)
                msg=t['teacher'][:-1]+[dict(role='user',content=t['teacher'][-1]['content'].split('\n',1)[0]+'\n'+draft)]
                cp=e.op.ids(e.tok,msg)
                assert max(len(p),len(cp),len(tp))+len(r)<=4096
                e.net.eval()
                def prob(ctx):
                    logits=e.warm.reference(e.net,ctx,r)
                    assert e.net.active_adapter=='default' and not logits.requires_grad
                    return logits.float().softmax(-1)
                u=prob(p);c=prob(cp);rev=prob(tp)
                target,mass=move(u,c,rev)
                if tag=='full':target=rev
                e.net.train()
                student=e.op.logits(e.net,p,r)
                assert student.requires_grad and len(student)==len(r)
                rec=step_loss(student,target)
                add(e.O/'trace.jsonl',dict(tag=tag,step=step,i=t['i'],id=t['id'],roll=r,copy=ref,cp=cp,text=e.tok.decode(r,skip_special_tokens=True),
                    mass=mass.tolist(),tv=((rev-c).abs().sum(-1)/2).tolist(),**rec))
                del student,target,u,c,rev,mass
    finally:torch.use_deterministic_algorithms(False)
    assert len(pars)==392 and all(p.grad is not None for p in pars)
    assert not any(p.grad is not None for n,p in e.net.named_parameters() if '.default.' not in n)
    norm=float(torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True))
    assert norm>0
    opt.step()
    add(e.O/'steps.jsonl',dict(tag=tag,step=step,lr=opt.param_groups[0]['lr'],norm=norm,ids=[t['i'] for t in batch]))
    print(tag,step,norm,flush=True)

def run():
    m=read(e.D/'manifest.json')
    assert m['stage']==sys.argv[1] and digest(__file__)==m['code']['worker.py'] and m['plan']==digest('plan.md')
    assert digest('objective.py')==m['code']['objective.py']
    assert m['parent']==e.WEIGHT and m['lr']==1e-5 and m['seed']==1216
    assert all(digest(e.D/f)==v for f,v in m['files'].items())
    e.load();train=rows(e.D/'train.jsonl');ts=rows(e.D/'check.jsonl')
    assert len(train)==m['steps']*2 and m['steps'] in (1,8)
    assert all(x.p==0 for x in e.net.modules() if isinstance(x,torch.nn.Dropout))
    raw=e.infer(ts,'plain',192,8)
    frozen=[]
    for j in range(m['steps']):
        ids=rollout(train[2*j:2*j+2],160);frozen.append(ids)
        add(e.O/'prior.jsonl',dict(step=j,roll=ids))
        print('prior',j,flush=True)
    for tag in m['arms']:
        torch.manual_seed(1216);e.restore(e.START)
        pars=[p for p in e.net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.)
        before=torch.cat([p.detach().flatten() for p in pars])
        for j in range(m['steps']):update(opt,pars,train[2*j:2*j+2],tag,j,frozen[j])
        opt.zero_grad(set_to_none=True);del opt
        e.net.eval();e.net.set_adapter('default')
        delta=e.audit(e.START,False)
        end=torch.cat([p.detach().flatten() for p in pars])
        dist=float((end-before).norm());assert dist>0
        dest=e.O/tag;e.net.save_pretrained(dest,selected_adapters=['default'])
        e.peft.set_peft_model_state_dict(e.net,e.warm.weights(dest),adapter_name='default')
        assert torch.equal(torch.cat([p.detach().flatten() for p in pars]),end)
        write(e.O/(tag+'_receipt.json'),dict(sha=digest(dest/e.W),delta=dist,effective=math.sqrt(sum(x*x for x in delta)),count=m['steps'],frozen=True))
        del before,end
        e.infer(ts,tag,192,8)
    assert digest(e.START/e.W)==e.WEIGHT
    write(e.O/'done.json',dict(sha={f.name:digest(f) for f in e.O.glob('*.json*')},entry=digest(__file__),steps=m['steps'],api=0,bs=8,
        penalty=e.net.generation_config.repetition_penalty,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':run()
