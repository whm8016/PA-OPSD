"""Zero-update paired teacher forcing and a genuine one-step 7B comparison. No remote judge."""
import sys,math
from pathlib import Path
import torch
import engine as e
from learn import forward
from task import read,write,rows,add,digest,facts
from loss import MODES,nll,objective
def make(rows,idx,with_error):
    return [dict(prompt=idx[r['i']]['prompt'],prefix=r['pre']+(r['bad'] if with_error else []),step=r['tail']) for r in rows]
def evaluate(rows,idx,with_error):
    x=make(rows,idx,with_error)
    z,y=forward(x)
    with torch.no_grad():
        alt,labels=forward(x,True)
        assert torch.equal(y,labels)
        error=float((z-alt)[y!=-100].abs().max())
        assert error<2.5
        del alt
        for j,r in enumerate(rows):
            assert y[j,y[j]!=-100].tolist()==r['tail']
    return z,y,error
@torch.no_grad()
def raw_prefix(rows,idx):
    z,y,err=evaluate(rows,idx,True)
    return nll(z,y),y,err
def step(rows,idx,mode,model):
    e.net.train()
    assert e.net.is_gradient_checkpointing and len(rows)==2
    assert all(m.p==0 for m in e.net.modules() if isinstance(m,torch.nn.Dropout))
    params=[v for v in e.net.parameters() if v.requires_grad]
    assert len(params)==392 and all(p.dtype==torch.float32 for p in params)
    do_update=mode!='probe'
    if do_update:
        opt=torch.optim.AdamW(params,lr=1e-5,weight_decay=0)
        opt.zero_grad(set_to_none=True)
        start=torch.cat([p.detach().flatten() for p in params])
    raw,ry,rerr=raw_prefix(rows,idx)
    with torch.set_grad_enabled(do_update):
        z,y,cerr=evaluate(rows,idx,False)
        assert torch.equal(ry,y)
        loss,w,ce=objective(z,y,raw,mode if do_update else 'ce')
    trace=[]
    with torch.no_grad():
        for j,r in enumerate(rows):
            ok=y[j].ne(-100);a=z[j,ok];k=r['tail'][0];bad=r['bad'][0]
            trace.append(dict(i=r['i'],labels=y[j].tolist(),raw=raw[j,ok].tolist(),clear=ce[j,ok].tolist(),
              w=w[j,ok].tolist(),margin=float(a[0,k]-a[0,bad]),rank=int((a[0]>a[0,k]).sum())+1,
              argmax=int(a[0].argmax()),support=int((ce[j,ok][1:]>raw[j,ok][1:]).sum())))
        del a
    log=dict(arm=mode,loss=float(loss.detach()),raw_shift=rerr,clear_shift=cerr,rows=trace)
    if do_update:
        legacy=z.detach().requires_grad_()
        old=(torch.nn.functional.cross_entropy(legacy.transpose(1,2),y,reduction='none')*w).sum(1).mean()
        oldgrad=torch.autograd.grad(old,legacy)[0]
        del legacy,old
        z.retain_grad()
        loss.backward()
        with torch.no_grad():
            assert not raw.requires_grad and not w.requires_grad and not z.grad[y==-100].count_nonzero()
            g=z.softmax(-1);a,c=torch.where(y!=-100);g[a,c,y[a,c]]-=1
            g*=w[:,:,None]/len(rows)
            err=float((g-z.grad).abs().max())
            log['legacy_error']=float((g-oldgrad).abs().max())
            print('GRAD',mode,err,log['legacy_error'],flush=True)
            del oldgrad
            assert err<2e-6
            assert all(p.grad is None for p in e.net.parameters() if not p.requires_grad)
            for j,r in enumerate(trace):
                r['grad']=z.grad[j].norm(dim=-1).tolist()
                assert max(r['grad'])>0
            del g,z
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.))
            assert math.isfinite(norm) and norm>0
            opt.step()
            assert all(int(opt.state[p]['step'])==1 for p in params)
            after,labels=forward(make(rows,idx,False))
            assert torch.equal(labels,y)
            aft=nll(after,y)
            for j,r in enumerate(trace):r['after']=aft[j,y[j]!=-100].tolist()
            end=torch.cat([p.detach().flatten() for p in params])
            changes=e.audit(model)
            log.update(lr=opt.param_groups[0]['lr'],err=err,delta=float((end-start).norm()),norm=norm,
                     effective=math.sqrt(sum(x*x for x in changes)))
            assert log['effective']>0 and log['delta']>0
            folder=e.O/mode
            e.net.save_pretrained(folder,selected_adapters=['default'])
            e.peft.set_peft_model_state_dict(e.net,e.warm.weights(folder),adapter_name='default')
            assert torch.equal(end,torch.cat([p.detach().flatten() for p in params]))
            write(e.O/(mode+'_receipt.json'),dict(count=1,sha=digest(folder/e.W),effective=log['effective'],delta=log['delta'],frozen=True))
    add(e.O/'trace.jsonl',log)
    print(mode,[r['i'] for r in rows],log['loss'],log.get('delta',0),flush=True)
def run(stage):
    assert __debug__
    m=read(e.D/'manifest.json')
    assert m['stage']==stage and m['mode'] in ('probe','short')
    for f,h in m['files'].items():assert digest(e.D/f)==h
    model=Path('../../tutor_transfer_20261216_r1/phase03/result/live')
    assert digest(model/e.W)==m['parent'] and digest(model/'adapter_config.json')==m['config']
    assert m['lr']==(0 if m['mode']=='probe' else 1e-5)
    e.START=model;e.WEIGHT=m['parent'];e.CONFIG=m['config']
    e.load()
    people=rows(e.D/'train.jsonl')
    idx={t['i']:t for t in people}
    original=model.parent/'live_train.jsonl'
    assert len(idx)==68 and digest(original)==m['previous']
    baseline={}
    for t,v in zip(people,rows(original),strict=True):
        assert e.op.ids(e.tok,t['public'])==t['prompt']==v['prompt']
        assert t['id']==v['id'] and v['prediction']==t['prediction']
        baseline[t['i']]=v
    examples=rows(e.D/'pairs.jsonl')
    assert len(examples)==6 and len({r['q'] for r in examples})==6
    for r in examples:
        t=idx[r['i']];v=baseline[t['i']]
        assert r['id']==t['id'] and t['role']!='confirm' and facts(t)[0]==r['q']
        p,b,y=r['pre'],r['bad'],r['tail']
        assert v['tokens'][:len(p+b+y)]==p+b+y and v['content']==r['x']+r['b']+r['y']
        assert e.tok.decode(p+y)==r['x']+r['y'] and e.tok.decode(y)==r['y']
    write(e.O/'setup.json',dict(entry=digest(__file__),loss=digest('loss.py'),learn=digest('learn.py'),
        snapshot=e.WEIGHT,mode=m['mode'],repetition=e.net.generation_config.repetition_penalty))
    if m['mode']=='probe':
        e.restore(model)
        for j in range(0,6,2):step(examples[j:j+2],idx,'probe',model)
        e.audit(model,True)
        e.infer(people[:32],'parent',limit=192,bs=16)
        e.audit(model,True)
    else:
        assert list(MODES)==m['arms']
        for arm in MODES:
            e.net.zero_grad(set_to_none=True)
            e.restore(model)
            step(examples[:2],idx,arm,model)
            e.infer(people[:32],arm,limit=192,bs=16)
            e.audit(model)
    write(e.O/'done.json',dict(peak=torch.cuda.max_memory_allocated(),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run(sys.argv[1])
