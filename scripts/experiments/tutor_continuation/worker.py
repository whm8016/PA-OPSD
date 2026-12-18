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
def step(rows,idx,mode,opt,tag,number):
    e.net.train()
    assert e.net.is_gradient_checkpointing and len(rows)==2
    assert all(m.p==0 for m in e.net.modules() if isinstance(m,torch.nn.Dropout))
    params=[v for v in e.net.parameters() if v.requires_grad]
    assert len(params)==392 and all(p.dtype==torch.float32 for p in params)
    assert mode in MODES
    do_update=True
    if do_update:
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
    log=dict(tag=tag,number=number,arm=mode,loss=float(loss.detach()),raw_shift=rerr,clear_shift=cerr,rows=trace)
    if do_update:
        z.retain_grad()
        loss.backward()
        with torch.no_grad():
            assert not raw.requires_grad and not w.requires_grad and not z.grad[y==-100].count_nonzero()
            g=z.softmax(-1);a,c=torch.where(y!=-100);g[a,c,y[a,c]]-=1
            g*=w[:,:,None]/len(rows)
            err=float((g-z.grad).abs().max())
            assert err<2e-6 and all(p.grad is None for p in e.net.parameters() if not p.requires_grad)
            for j,r in enumerate(trace):
                r['grad']=z.grad[j].norm(dim=-1).tolist()
                assert max(r['grad'])>0
            del g,z
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.))
            assert math.isfinite(norm) and norm>0
            opt.step()
            assert all(int(opt.state[p]['step'])==number for p in params)
            after,labels=forward(make(rows,idx,False))
            assert torch.equal(labels,y)
            aft=nll(after,y)
            for j,r in enumerate(trace):r['after']=aft[j,y[j]!=-100].tolist()
            end=torch.cat([p.detach().flatten() for p in params])
            log.update(lr=opt.param_groups[0]['lr'],err=err,delta=float((end-start).norm()),norm=norm)
            assert log['delta']>0
    add(e.O/'trace.jsonl',log)
    print('STEP',tag,number,[r['i'] for r in rows],log['loss'],log['delta'],flush=True)

def run(stage):
    m=read(e.D/'manifest.json')
    assert __debug__ and m['stage']==stage and m['lr']==1e-5
    for f,h in m['files'].items():assert digest(e.D/f)==h
    original=Path('../../tutor_transfer_20261216_r1/phase03/result')
    base=original/'live'
    assert digest(base/e.W)==m['parent'] and digest(base/'adapter_config.json')==m['config']
    e.START=base;e.WEIGHT=m['parent'];e.CONFIG=m['config']
    e.load()
    people=rows(e.D/'train.jsonl')
    conf=rows(e.D/'confirm.jsonl')
    idx={t['i']:t for t in people}
    assert len(idx)==68 and len(conf)==18
    assert all(t['prompt']==e.op.ids(e.tok,t['public']) for t in people+conf)
    assert not set(idx)&{t['i'] for t in conf}
    histories={}
    for source,h in m['origins'].items():
        f=original/'live_train.jsonl' if source=='parent' else Path('..')/source/'result/live_train.jsonl'
        assert digest(f)==h
        for t,v in zip(people,rows(f),strict=True):
            assert t['id']==v['id'] and t['prompt']==v['prompt'] and t['prediction']==v['prediction']
            histories[source,t['i']]=v
    write(e.O/'setup.json',dict(entry=digest(__file__),loss=digest('loss.py'),learn=digest('learn.py'),
        snapshot=e.WEIGHT,prior=m['prior'],repetition=e.net.generation_config.repetition_penalty))
    def show(tag,start=0,stop=18):
        assert start%6==stop%6==0
        for j in range(start,stop,6):e.infer(conf[j:j+6],tag+'_c'+str(j//6+1),limit=192,bs=6)
    if stage.startswith('cycle') and m['loaded']==0:
        e.restore(base);show('parent');e.audit(base,True)
    for tag,mode in m['arms'].items():
        e.net.zero_grad(set_to_none=True)
        e.restore(base)
        pars=[p for p in e.net.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(pars,lr=1e-5,weight_decay=0)
        k=m['loaded']
        if k:
            assert tag=='live'
            folder=Path('..')/m['prior']/'result'
            assert digest(folder/tag/e.W)==m['weight'] and digest(folder/'state.pt')==m['state']
            e.peft.set_peft_model_state_dict(e.net,e.warm.weights(folder/tag),adapter_name='default')
            e.audit(base)
            opt.load_state_dict(torch.load(folder/'state.pt',map_location='cpu',weights_only=True))
            assert all(int(opt.state[p]['step'])==k for p in pars)
            show('previous',k*2,k*2+6)
        start=torch.cat([p.detach().flatten() for p in pars])
        seq=read(e.D/(tag+'.json'))
        assert len(seq)==(6 if tag=='live' else 18)
        for j in range(0,len(seq),2):
            batch=seq[j:j+2]
            for r in batch:
                t=idx[r['i']];v=histories[r['origin'],r['i']]
                assert t['role'] in ['studentA','studentB'] and t['id']==r['id'] and facts(t)[0]==r['q']
                p,u,y=r['pre'],r['bad'],r['tail']
                assert v['tokens'][:len(p+u+y)]==p+u+y and v['content']==r['x']+r['b']+r['y']
                assert e.tok.decode(p+y)==r['x']+r['y'] and e.tok.decode(y)==r['y'] and y[0]!=u[0]
            step(batch,idx,mode,opt,tag,k+j//2+1)
        count=k+len(seq)//2
        end=torch.cat([p.detach().flatten() for p in pars])
        changes=e.audit(base)
        folder=e.O/tag
        e.net.save_pretrained(folder,selected_adapters=['default'])
        receipt=dict(count=count,loaded=k,sha=digest(folder/e.W),delta=float((end-start).norm()),
            effective=math.sqrt(sum(x*x for x in changes)),frozen=True,mode=mode)
        if tag=='live' and count<9:
            torch.save(opt.state_dict(),e.O/'state.pt')
            receipt['state']=digest(e.O/'state.pt')
        write(e.O/(tag+'_receipt.json'),receipt)
        e.peft.set_peft_model_state_dict(e.net,e.warm.weights(folder),adapter_name='default')
        assert torch.equal(end,torch.cat([p.detach().flatten() for p in pars]))
        del end,start,opt
        if tag=='live':
            e.infer(people,'live_train',limit=192,bs=16)
        if count==9:show(tag)
        else:show(tag,k*2,k*2+6)
        e.audit(base)
    write(e.O/'done.json',dict(peak=torch.cuda.max_memory_allocated(),hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))
if __name__=='__main__':run(sys.argv[1])
