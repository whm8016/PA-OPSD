"""Run in a pinned package on BUPT. Do not use any semantic judge."""
from pathlib import Path
import sys,math,torch
import torch.nn.functional as F
import engine as e
import task
from task import read,write,add,rows,digest
from blocks import group_examples,pick
from objective import loss_parts,check_gradient

O=Path('result')
P=Path('panel')
ARMS=['live','fixed','ce','random']
LR=2e-5

def examples(item,phrase='fit',rev=False):
    return group_examples(item,phrase,rev,task,e.tok,e.op.ids)

def signs(xs,z):
    return z.new_tensor([x['sign'] for x in xs[::2]])

@torch.no_grad()
def probe(items,tag,phrase='fit',rev=False):
    vals=[]
    e.net.eval()
    for i,item in enumerate(items):
        xs=examples(item,phrase,rev)
        z,y=e.forward(xs)
        _,r=loss_parts(z,y,signs(xs,z))
        cell=r['cell'][0].tolist()
        record=dict(key=item['key'],cur=xs[0]['cur'],m=r['margin'].item(),
            hits=sum(v>0 for v in cell),cell=cell,nll=r['nll'][0].tolist(),
            signs=[x['sign'] for x in xs[::2]],suffix=[x['target'] for x in xs[:2]],
            prefixes=[x['prefix'] for x in xs[:4:2]],canonical=[x['canonical'] for x in xs],
            prompt=[x['prompt'] for x in xs[::4]],phrase=phrase,rev=rev)
        assert math.isfinite(record['m'])
        vals.append(record)
        add(O/(tag+'.jsonl'),record)
        if len(vals)%32==0:print(tag,len(vals),flush=True)
    print(tag,'all',sum(x['hits']==4 for x in vals),len(vals),flush=True)
    return vals

def step(tag,path,items,weight):
    e.restore(path)
    pars=[p for p in e.net.parameters() if p.requires_grad]
    assert len(pars)==392
    optimizer=torch.optim.AdamW(pars,lr=LR,weight_decay=0.0)
    records=[]
    for i,item in enumerate(items):
        xs=examples(item)
        e.net.train()
        optimizer.zero_grad(set_to_none=True)
        z,targets=e.forward(xs)
        z.retain_grad()
        discrepancy=[]
        if i==0:
            with torch.no_grad():
                for j in (0,1,6,7):
                    x=xs[j]
                    v=e.op.logits(e.net,x['prompt']+x['prefix'],x['target']).float()
                    discrepancy.append((v-z[j,-len(v):]).abs().max().item())
                assert max(discrepancy)<2.5,discrepancy
                initial=z.detach().cpu()
        y=signs(xs,z)
        val,r=loss_parts(z,targets,y,weight)
        val.backward()
        audit=check_gradient(z,targets,y,r,weight)
        norm=torch.nn.utils.clip_grad_norm_(pars,1.0).item()
        assert math.isfinite(norm) and norm>0
        optimizer.step()
        rec=dict(step=i+1,key=item['key'],loss=val.item(),CE=r['ce'].tolist(),
            m=r['margin'].item(),weight=weight,lr=optimizer.param_groups[0]['lr'],
            single_delta=discrepancy,target=targets.tolist(),audit=audit,
            supervised=int(((y[:,None]==y.new_tensor([[1,-1]])).reshape(-1,1)*r['keep']).sum().item()),
            all_tokens=int(r['keep'].sum().item()),grad=norm)
        add(O/(tag+'_examples.jsonl'),xs)
        add(O/(tag+'_updates.jsonl'),rec)
        records.append(rec)
        del z,val,r
    e.net.eval()
    delta=e.audit(path)
    dest=O/tag
    e.net.save_pretrained(dest,selected_adapters=['default'])
    with torch.no_grad():
        first=examples(items[0])
        after=e.forward(first)[0].cpu()
        change=(after-initial).norm().item()
        assert change>0
        e.restore(dest)
        assert torch.equal(e.forward(first)[0].cpu(),after)
    receipt=dict(tag=tag,sha=digest(dest/e.W),parent=digest(path/e.W),steps=len(records),
        supervised=sum(x['supervised'] for x in records),all_tokens=sum(x['all_tokens'] for x in records),
        min_norm=min(x['grad'] for x in records),l2=math.sqrt(sum(v*v for v in delta)),
        updated=len(delta),logits=change,reference_equal=True,reloaded=True)
    write(O/(tag+'_receipt.json'),receipt)
    print(receipt,flush=True)
    return dest

def smoke():
    sample=rows(P/'smoke.jsonl')
    pre=probe(sample,'zero')
    probe(sample,'held','held')
    one=[next(b for b in sample if b['key']==pick(pre,1216,1)[0]['key'])]
    small=[case for b in sample[:2] for case in b['cases']]
    e.infer(small,'before',192,4)
    for arm,w in [('ce',0.),('live',1.)]:
        step(arm,e.START,one,w)
        probe(one,arm+'_after')
        e.infer(small,arm+'_free',192,4)
    write(O/'done.json',dict(steps=2,api=0))

def preflight():
    items=rows(P/'admit.jsonl')
    for rev in [False,True]:probe(items,'confirm'+str(int(rev)),'held',rev)
    probe(items,'trainform')
    e.audit(e.START,True)
    write(O/'done.json',dict(steps=0,api=0))

def train():
    paths={k:e.START for k in ARMS}
    history=[]
    for k in range(1,4):
        incoming=rows(P/f'r{k}.jsonl')
        lookup={x['key']:x for x in incoming}
        e.restore(e.START)
        initial=probe(incoming,'initial'+str(k))
        if k>1:
            e.restore(paths['live'])
            actual=probe(incoming,'current'+str(k))
        else:actual=initial
        for arm in ARMS:
            selected=pick(actual if arm=='live' else initial,1216+k,8,arm=='random')
            tag=arm+str(k)
            teaching=[lookup[u['key']] for u in selected]
            origin=paths[arm]
            if k==1 and arm=='fixed':
                assert initial==actual
                trained=paths['live']
            else:trained=step(tag,origin,teaching,float(arm!='ce'))
            paths[arm]=trained
            record=dict(k=k,arm=arm,items=[r['key'] for r in selected],
              parent=digest(origin/e.W),sha=digest(trained/e.W),actual=trained.name)
            history.append(record)
            add(O/'history.jsonl',record)
    write(O/'done.json',history)

def test(mode):
    src=Path('../fit01/result')
    assert len(read(src/'done.json'))==12
    group=rows(P/(mode+'.jsonl'))
    for arm in ['start']+ARMS:
        path=e.START if arm=='start' else src/(arm+'3')
        e.restore(path)
        write(O/(arm+'_model.json'),dict(sha=digest(path/e.W)))
        if mode=='original':
            e.infer(group,arm+'_A',192,16)
        else:
            for rev in [False,True]:probe(group,arm+str(int(rev)),'held',rev)
    write(O/'done.json',dict(n=len(group),steps=0,api=0))

if __name__=='__main__':
    stage=sys.argv[1]
    # Shared model initialization, frozen adapter verification and fused forward.
    e.load()
    write(O/'run.json',dict(stage=stage,code={n:digest(n) for n in ['engine.py','task.py','train.py','blocks.py','objective.py','run.sh']},
          seed=1216,lr=LR,cells=4,choices=2,supervision='local CE plus signed block contrast',
          batch=8,gradient_accumulation=1,free_limit=192,fit=['做对了','没做对'],held=['答对了','答错了']))
    mode=''.join(x for x in stage if x.isalpha())
    if mode=='smoke':smoke()
    elif mode=='confirm':preflight()
    elif mode=='fit':train()
    elif mode in ('gate','dev','original'):test(mode)
    else:raise ValueError(stage)
