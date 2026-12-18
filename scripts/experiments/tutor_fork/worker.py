"""One on-policy math decision with two genuinely observed next-token choices."""
from pathlib import Path
import sys,math,torch
from torch.nn import functional as F
import engine as e
from learn import forward
from task import rows,read,digest,write,add
BASE=Path('../../tutor_branch_20261216_r1/drop01/result')
@torch.no_grad()
def cross(model,t,c):
    e.net.eval()
    p=c['prefix'];a,b=c['positive'],c['negative']
    for tag,op in [('mul',a),('add',b)]:
        x,m=e.pack([t['prompt']+p+[op]])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ids=e.net.generate(x,attention_mask=m,max_new_tokens=192-len(p)-1,do_sample=False,pad_token_id=e.tok.eos_token_id,use_cache=True)
        tokens=ids[0,len(t['prompt']):].tolist()
        assert tokens[:65]==p+[op]
        add(e.O/'cross.jsonl',dict(model=model,operator=tag,id=t['id'],tokens=tokens,content=e.tok.decode(tokens,skip_special_tokens=True)))
@torch.no_grad()
def read_position(t,c):
    e.net.eval()
    ids,m=e.pack([t['prompt']+c['prefix']])
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=e.net(input_ids=ids,attention_mask=m,position_ids=(m.cumsum(1)-1).clamp_min(0),logits_to_keep=1,use_cache=False).logits[0,-1].float()
    a,b=c['positive'],c['negative']
    return dict(mul=float(z[a]),add=float(z[b]),top=int(z.argmax()),gap=float(z[a]-z[b]))
def objective(z,y,tag,a,b):
    with torch.no_grad():
        expected=z.softmax(-1)
        expected.scatter_add_(2,y.unsqueeze(-1),-torch.ones_like(y.unsqueeze(-1),dtype=z.dtype))
        expected/=y.numel()
    if tag=='pair':
        assert y.numel()==1 and y.item()==a and a!=b
        gap=z[0,0,b]-z[0,0,a]
        with torch.no_grad():
            expected.zero_()
            expected[0,0,b]=gap.sigmoid()
            expected[0,0,a]=-gap.sigmoid()
        return F.softplus(gap),expected
    assert tag in ('token','equation','legacy')
    return F.cross_entropy(z.transpose(1,2),y),expected
def step(tag,t,c,m):
    e.net.zero_grad(set_to_none=True);e.restore(e.START)
    before=read_position(t,c)
    if tag=='legacy':p,y=c['old_prefix'],c['old']
    else:p,y=c['prefix'],c['equation'] if tag=='equation' else [c['positive']]
    ps=[dict(prompt=t['prompt'],prefix=p,step=y)]
    pars=[u for u in e.net.parameters() if u.requires_grad]
    assert len(pars)==392 and all(u.dtype==torch.float32 for u in pars)
    start=torch.cat([u.detach().flatten() for u in pars])
    opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.)
    e.net.train()
    assert e.net.is_gradient_checkpointing
    z,labels=forward(ps)
    with torch.no_grad():
        ref,lab=forward(ps,True)
        assert labels.tolist()==lab.tolist()==[y]
        shift=float((ref-z).abs().max())
        assert shift<2.5
        del ref
    z.retain_grad()
    loss,expected=objective(z,labels,tag,c['positive'],c['negative'])
    loss.backward()
    with torch.no_grad():
        err=float((z.grad-expected).abs().max())
        assert err<2e-6 and all(u.grad is None for u in e.net.parameters() if not u.requires_grad)
        assert all(u.grad is not None for u in pars)
        if tag=='pair':assert int(z.grad.count_nonzero())==2 and float(z.grad[0,0,c['positive']])<0
        norm=float(torch.nn.utils.clip_grad_norm_(pars,1.))
        assert norm>0 and math.isfinite(norm)
        opt.step()
        assert all(int(opt.state[u]['step'])==1 for u in pars)
        delta=float((torch.cat([u.detach().flatten() for u in pars])-start).norm())
        changes=e.audit(e.START)
        assert delta>0 and len(changes)==196
        folder=e.O/tag;e.net.save_pretrained(folder,selected_adapters=['default'])
        after=read_position(t,c)
        v=dict(tag=tag,before=before,after=after,loss=float(loss),norm=norm,err=err,shift=shift,lr=opt.param_groups[0]['lr'],prefix=p,labels=y,grad=z.grad.norm(dim=-1).tolist(),nz=int(z.grad.count_nonzero()),delta=delta,count=1,sha=digest(folder/e.W),frozen=True)
        write(e.O/(tag+'_receipt.json'),v)
        print(tag,'step',before,after,delta,flush=True)
def run():
    m=read(e.D/'manifest.json')
    assert __debug__ and sys.argv[1]==m['stage']
    for k,h in m['files'].items():assert digest(e.D/k)==h
    for k,h in m['models'].items():
        assert digest(BASE/k/e.W)==h and digest(BASE/k/'adapter_config.json')==m['config']
    e.START=BASE/'omit149';e.WEIGHT=m['parent'];e.CONFIG=m['config']
    e.load()
    ts=rows(e.D/'train.jsonl');extra=rows(e.D/'extra.jsonl')
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in ts+extra)
    t=ts[13];c=read(e.D/'choice.json')
    assert t['i']==c['i']==263 and e.tok.decode(c['equation'])==' × 2 + 6'
    assert all(d.p==0 for d in e.net.modules() if isinstance(d,torch.nn.Dropout))
    if m['kind']=='probe':
        assert m['lr']==0
        for k in ('full','omit149'):
            e.restore(BASE/k)
            pred=e.infer(ts,k,limit=192,bs=16)
            gt=rows(e.D/(k+'_ref.jsonl'))
            assert [v['tokens'] for v in gt]==[v['tokens'] for v in pred]
            print(k,read_position(t,c),flush=True)
            cross(k,t,c)
            e.audit(BASE/k,True)
            assert all(u.grad is None for u in e.net.parameters())
        e.infer(extra,'initial_extra',limit=192,bs=6)
    else:
        assert m['lr']==1e-5 and m['kind']=='short'
        for tag in ['pair','token','equation','legacy']:
            step(tag,t,c,m)
            e.infer(ts,tag,limit=192,bs=16)
            e.infer(extra,tag+'_extra',limit=192,bs=6)
            e.audit(e.START)
    write(e.O/'done.json',dict(worker=digest(__file__),hashes={f.name:digest(f) for f in e.O.glob('*.json*')},seed=1216,main_batch=16,extra_batch=6,cross_batch=1))
if __name__=='__main__':run()
