"""Same targets in all arms. Only the order of the first two sentences changes."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import engine as e
import learn
import torch,sys,math
import torch.nn.functional as F
from task import add,read,rows,digest,write,status,Path
def weights(labels,examples):
    valid=labels.ne(-100)
    return valid.float()/valid.sum(1,keepdim=True)/len(examples)
def terms(z,y):
    return F.cross_entropy(z.reshape(-1,z.shape[-1]),y.flatten(),reduction='none').reshape_as(y)
def update(tag,j,xs,opt,pars):
    # Keep engine inference unchanged. Use deterministic math SDPA for train backward.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        torch.use_deterministic_algorithms(True)
        try:
            return deterministic_update(tag,j,xs,opt,pars)
        finally:
            torch.use_deterministic_algorithms(False)
def deterministic_update(tag,j,xs,opt,pars):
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
            g=g[-len(t['step']):];u=t['boundary'];v=t['other']
            part.append([float(g[:u].norm()),float(g[u:v].norm()),float(g[v:].norm())])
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

def ordered(t,first):
    a,b=('H','M') if first=='H' else ('M','H')
    s=t['seq']
    return dict(t,prefix=[],step=s[a]+s[b]+s['Q']+[151645],boundary=len(s[a]),other=len(s[a])+len(s[b]))
@torch.no_grad()
def feedback(ts,tag):
    e.net.eval();dec={}
    for t in ts:
        xs=[ordered(t,k) for k in 'HM']
        z,y=learn.forward(xs)
        assert (y!=-100).all() and y.tolist()==[u['step'] for u in xs]
        losses=terms(z,y).tolist()
        record={}
        for j,keys in enumerate(('HM','MH')):
            start=0
            for k in keys:
                i,h=t['spans'][k]
                vals=losses[j][start+i:start+h]
                record[k+keys[0]]=sum(vals)/len(vals)
                start+=len(t['seq'][k])
        harm_h=record['HM']-record['HH']
        harm_m=record['MH']-record['MM']
        choice='M' if harm_m>harm_h else 'H'
        dec[str(t['i'])]=choice
        add(e.O/'policies.jsonl',dict(i=t['i'],tag=tag,losses=losses,scores=record,harm_h=harm_h,harm_m=harm_m,choice=choice))
        del z,y
    print('ORDERS',tag,list(dec.values()).count('H'),list(dec.values()).count('M'),flush=True)
    return dec
def run():
    stage=sys.argv[1];m=read(e.D/'manifest.json')
    assert __debug__ and stage==m['stage'] and m['seed']==1216 and m['parent']==e.WEIGHT and digest('plan.md')==m['plan']
    for f,h in m['files'].items():assert digest(e.D/f)==h
    for f,h in m['code'].items():assert digest(f)==h
    e.load();e.restore(e.START)
    ts=rows(e.D/'train.jsonl');hold=rows(e.D/'hold.jsonl')
    assert 8<=len(ts)<=16 and len(ts)%2==0 and len(hold)==19
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in ts+hold)
    assert len(set(x['id'].split('||')[0] for x in ts+hold))==len(ts)+len(hold)
    assert e.tok.eos_token_id==151645
    for t in ts:
        for key in ('HMQ','MHQ'):
            ids=ordered(t,key[0])['step'][:-1]
            text=''.join(t['parts'][k] for k in key)
            assert e.tok.decode(ids)==text and e.tok.encode(text,add_special_tokens=False)==ids
    idx={t['i']:t for t in ts}
    if m['mode']=='read':
        replay=rows(e.D/'replay.jsonl');raw=e.infer(replay,'replay',192,12)
        assert len(raw)==12 and all(t['expected']==x['tokens'] for t,x in zip(replay,raw,strict=True))
        feedback(ts,'parent');e.infer(hold,'parent',192,16)
        e.audit(e.START,True)
        assert all(p.grad is None for p in e.net.parameters())
    elif m['mode']=='train':assert len(set(m['prior'].values()))==2
    for arm in m['arms']:
        e.net.zero_grad(set_to_none=True);e.restore(e.START)
        pars=[p for n,p in e.net.named_parameters() if p.requires_grad]
        assert len(pars)==392 and all(p.dtype==torch.float32 for p in pars)
        opt=torch.optim.AdamW(pars,lr=m['lr'],weight_decay=0.)
        count=0
        for r,order in enumerate(m['order'],1):
            tag=arm+str(r)
            assert sorted(order)==sorted(idx)
            before=torch.cat([p.detach().flatten() for p in pars])
            current=feedback(ts,tag)
            if r==1:assert current==m['prior']
            allowed={'live':current,'fixed':m['prior'],'history':dict.fromkeys(current,'H'),'math':dict.fromkeys(current,'M')}[arm]
            route={k:allowed[str(k)] for k in order}
            add(e.O/'routes.jsonl',dict(tag=tag,route=route,measured=current))
            if m['mode']=='short':order=order[:2]
            for j in range(0,len(order),2):
                update(tag,j//2,[ordered(idx[k],route[k]) for k in order[j:j+2]],opt,pars);count+=1
            assert all(int(opt.state[p]['step'])==count for p in pars)
            opt.zero_grad(set_to_none=True)
            end=torch.cat([p.detach().flatten() for p in pars])
            diff=float((end-before).norm());assert diff>0 and m['lr']==opt.param_groups[0]['lr']
            changes=e.audit(e.START)
            dest=e.O/tag
            e.net.save_pretrained(dest,selected_adapters=['default'])
            write(e.O/(tag+'_receipt.json'),dict(name=tag,stage=stage,count=count,lr=m['lr'],frozen=True,delta=diff,
                    effective=math.sqrt(sum(v*v for v in changes)),sha=digest(dest/e.W)))
            e.peft.set_peft_model_state_dict(e.net,e.warm.weights(dest),adapter_name='default')
            assert torch.equal(torch.cat([p.detach().flatten() for p in pars]),end)
            del end,before
            torch.cuda.empty_cache()
            e.infer(hold[:16] if m['mode']=='short' else hold,tag,192,16)
            e.audit(e.START)
            if m['mode']=='short':break
        del opt
    write(e.O/'done.json',dict(peak=torch.cuda.max_memory_allocated(),entry=digest(__file__),penalty=e.net.generation_config.repetition_penalty,
       hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run()
