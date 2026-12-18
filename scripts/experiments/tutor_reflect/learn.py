"""On-policy 7B student and a frozen adapter with reviewed private feedback."""
import engine as e
from task import read,rows,write,add,digest,Path
import sys,torch,time,math
from objective import forward_kl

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

def update(opt,pars,batch,tag,step):
    ids=rollout(batch,160)
    opt.zero_grad(set_to_none=True)
    assert len(batch)==len(ids)==2 and e.net.is_gradient_checkpointing
    torch.use_deterministic_algorithms(True)
    try:
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            for t,r in zip(batch,ids,strict=True):
                p=t['prompt'];tp=t['private'][tag]
                assert p==e.op.ids(e.tok,t['public']) and tp==e.op.ids(e.tok,t['teacher'][tag]) and p!=tp
                e.net.eval()
                target=e.warm.reference(e.net,tp,r)
                assert e.net.active_adapter=='default' and not target.requires_grad
                e.net.train()
                student=e.op.logits(e.net,p,r)
                assert student.requires_grad and len(student)==len(r)
                if not step:
                    with torch.no_grad():
                        first=e.op.logits(e.net,p,r[:1])
                        assert torch.allclose(first.float().log_softmax(-1),student[:1].float().log_softmax(-1),atol=1.)
                rec=forward_kl(student,target,2)
                add(e.O/'trace.jsonl',dict(tag=tag,step=step,i=t['i'],id=t['id'],roll=r,text=e.tok.decode(r,skip_special_tokens=True),**rec))
                del student,target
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
    assert len(train)==m['steps']*2 and m['steps'] in (1,12)
    assert all(x.p==0 for x in e.net.modules() if isinstance(x,torch.nn.Dropout))
    raw=e.infer(ts,'plain',192,4)
    for tag in m['arms']:
        torch.manual_seed(1216);e.restore(e.START)
        pars=[p for p in e.net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.)
        before=torch.cat([p.detach().flatten() for p in pars])
        for j in range(m['steps']):update(opt,pars,train[2*j:2*j+2],tag,j)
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
        e.infer(ts,tag,192,4)
    assert digest(e.START/e.W)==e.WEIGHT
    write(e.O/'done.json',dict(sha={f.name:digest(f) for f in e.O.glob('*.json*')},entry=digest(__file__),steps=m['steps'],api=0,bs=4,
        penalty=e.net.generation_config.repetition_penalty,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':run()
