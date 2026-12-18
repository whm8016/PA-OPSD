"""Re-identify previously verified claims in each current student's own free generations."""
from pathlib import Path
import os,copy,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,random,math,torch
import engine as e
from learn import forward
from loss import classify,priorities,objective
from task import read,write,rows,add,digest
def save(tag,data):add(e.O/(tag+'.jsonl'),data)
def encode(t):
    return [dict(prompt=t['prompt'],prefix=c['prefix'],step=c['step']) for c in t['traces']]
def update(t,tag,step,scale,check):
    xs=encode(t)
    z,y=forward(xs)
    assert all(u[u!=-100].tolist()==x['step'] for u,x in zip(y,xs,strict=True))
    shift=None
    if check:
        with torch.no_grad():
            alt,labels=forward(xs,True)
            assert torch.equal(labels,y)
            shift=float((z-alt).abs()[y!=-100].max())
            assert shift<2.5,shift
            del alt
    z.retain_grad()
    loss,nll,expected=objective(z,y,tag)
    (scale*loss).backward()
    with torch.no_grad():
        err=float((z.grad-expected*scale).abs().max())
        assert err<2e-6 and not z.grad[y==-100].count_nonzero()
        g=z.grad.norm(dim=-1)
        assert g[0].sum()>0
        if tag=='ce':assert not g[1:].count_nonzero()
        else:assert (g[1:].sum(1)>0).all()
        rec=dict(i=t['i'],tag=tag,step=step,scale=scale,labels=y.tolist(),nll=nll.tolist(),loss=float(loss),err=err,grad=g.tolist(),shift=shift)
        save('grad',rec)
    return rec
@torch.no_grad()
def check_after(t,tag):
    z,y=forward(encode(t))
    val,nll,_=objective(z,y,tag)
    return dict(nll=nll.tolist(),loss=float(val))
def observe(ts,name):
    out=e.infer(ts,name,limit=80,bs=8)
    return {t['i']:classify(t,r) for t,r in zip(ts,out,strict=True)}
def fingerprint(pars,opt):
    h=hashlib.sha256()
    for u in pars:
        for x in [u,*[opt.state[u][k] for k in ('step','exp_avg','exp_avg_sq')]]:
            h.update(x.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def run_arm(tag,m,ts,base,dev,fork):
    e.net.zero_grad(set_to_none=True);e.restore(e.START)
    pars=[u for u in e.net.parameters() if u.requires_grad]
    assert len(pars)==392 and all(x.p==0 for x in e.net.modules() if isinstance(x,torch.nn.Dropout))
    start=torch.cat([u.detach().flatten() for u in pars])
    opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.,foreach=False)
    idx={t['i']:t for t in ts}
    plan=list(idx)*3
    if tag=='pool':random.Random(1216).shuffle(plan)
    steps=0;old={};receipts=[]
    for rnd in range(1,1+m['rounds']):
        if rnd==1 and tag in ('static','shadow'):
            with torch.no_grad():
                for u,v in zip(pars,fork['params'],strict=True):u.copy_(v)
            opt.load_state_dict(copy.deepcopy(fork['opt']))
            torch.set_rng_state(fork['cpu'])
            torch.cuda.set_rng_state(fork['cuda'])
            steps=fork['steps']
            assert all(int(opt.state[u]['step'])==steps for u in pars)
            assert fingerprint(pars,opt)==fork['sha']
            e.audit(e.START)
            write(e.O/(tag+'_inherits.json'),dict(source='live',steps=steps,sha=fork['sha']))
            receipts.append(fork['receipt'])
            old=base
            print(tag,'inherited',steps,fork['sha'],flush=True)
            continue
        state=base if rnd==1 else observe(ts,f'{tag}_round{rnd}')
        if tag=='live':weights=priorities(state,old)
        elif tag=='ce':weights={i:1. for i in idx}
        else:weights=priorities(base,{})
        save('feedback',dict(tag=tag,rnd=rnd,observed=state,weights=weights))
        old=state
        torch.use_deterministic_algorithms(True)
        for j in range(0,8,4):
            e.net.train()
            assert e.net.is_gradient_checkpointing
            steps+=1;opt.zero_grad(set_to_none=True)
            offset=8*(rnd-1)+j;people=plan[offset:offset+4]
            records=[update(idx[i],tag,steps,weights[i]/4,steps==1 and a==0) for a,i in enumerate(people)]
            assert all(x.grad is None for x in e.net.parameters() if not x.requires_grad)
            assert all(u.grad is not None for u in pars)
            norm=float(torch.nn.utils.clip_grad_norm_(pars,1.))
            assert math.isfinite(norm) and norm>0
            opt.step()
            assert all(int(opt.state[u]['step'])==steps for u in pars)
            delta=float((torch.cat([u.detach().flatten() for u in pars])-start).norm())
            assert delta>0
            post=check_after(idx[people[0]],tag) if steps==1 else None
            info=dict(tag=tag,step=steps,round=rnd,people=people,grad=norm,lr=opt.param_groups[0]['lr'],delta=delta,
                after=post,loss=sum(r['loss']*r['scale'] for r in records))
            save('steps',info);print(tag,steps,norm,delta,flush=True)
            if m['kind']=='short':break
        changes=e.audit(e.START)
        torch.use_deterministic_algorithms(False)
        assert len(changes)==196 and all(v>0 for v in changes)
        receipts.append(dict(rnd=rnd,steps=steps,effective=math.sqrt(sum(v*v for v in changes)),delta=delta))
        if tag=='live' and rnd==1:
            fork.update(params=[x.detach().cpu().clone() for x in pars],opt=copy.deepcopy(opt.state_dict()),steps=steps,
                        cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),sha=fingerprint(pars,opt),receipt=receipts[-1])
            write(e.O/'fork.json',dict(steps=steps,sha=fork['sha']))
    if tag=='shadow':
        sha=fingerprint(pars,opt)
        write(e.O/'shadow.json',dict(sha=sha,match=sha==read(e.O/'static_end.json')['sha']))
        print('duplicate static',read(e.O/'shadow.json'),flush=True)
        return
    if tag=='static':write(e.O/'static_end.json',dict(sha=fingerprint(pars,opt)))
    folder=e.O/tag;e.net.save_pretrained(folder,selected_adapters=['default'])
    write(e.O/(tag+'_receipt.json'),dict(tag=tag,delta=delta,rounds=receipts,sha=digest(folder/e.W),frozen=True,steps=steps))
    e.infer(ts,tag+'_train',limit=192,bs=8)
    e.infer(dev,tag+'_dev',limit=192,bs=12)
    e.audit(e.START)
def run():
    m=read(e.D/'manifest.json')
    assert __debug__ and m['stage']==sys.argv[1] and m['parent']==e.WEIGHT and m['lr']==1e-5 and m['seed']==1216
    for k,h in m['files'].items():assert digest(e.D/k)==h
    for k,h in m['code'].items():assert digest(k)==h
    assert digest('plan.md')==m['plan']
    e.load();e.restore(e.START)
    ts,dev,replay=[rows(e.D/(k+'.jsonl')) for k in ('train','dev','replay')]
    assert len(ts)==8 and len(dev)==24 and len(replay)==12
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in ts+dev+replay)
    for t in ts:
        for c in t['traces']:
            assert e.tok.decode(c['step'])==c['target'] and len(c['prefix']+c['step'])<=80
    short=m['kind']=='short'
    if short:
        out=e.infer(replay,'restore',limit=192,bs=12)
        assert [x['tokens'] for x in out]==[x['expected'] for x in replay]
        dev=dev[:12]
    else:assert m['kind']=='fit' and m['rounds']==3
    e.infer(dev,'base_dev',limit=192,bs=12)
    base=observe(ts,'base_round1')
    assert all(p.grad is None for p in e.net.parameters())
    e.audit(e.START,True)
    fork={}
    for tag in m['arms']:run_arm(tag,m,ts,base,dev,fork)
    if short:
        pars=[u for u in e.net.parameters() if u.requires_grad]
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.,foreach=False)
        e.net.zero_grad(set_to_none=True);e.restore(e.START)
        with torch.no_grad():
            for u,v in zip(pars,fork['params'],strict=True):u.copy_(v)
        opt.load_state_dict(copy.deepcopy(fork['opt']))
        assert fingerprint(pars,opt)==fork['sha']
        write(e.O/'restore_check.json',dict(match=True,sha=fork['sha']))
    else:run_arm('shadow',m,ts,base,dev,fork)
    write(e.O/'done.json',dict(arms=m['arms'],frozen=True,entry=digest(__file__),generation={'replay':12,'train':8,'dev':12,'scan':80,'reply':192},
        hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
