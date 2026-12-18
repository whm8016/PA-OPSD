import sys
import engine as e
from skill import matched,rows,read,write,digest

from skill import objective,examples,select,gradcheck,add,claim
import math,random,torch
from pathlib import Path

def forward(xs):
    ps = [x["prompt"] + x["target"][:-1] for x in xs]
    a, mask = e.pack(ps)
    pos = (mask.cumsum(1) - 1).clamp_min(0)
    n = max(len(x["target"]) for x in xs)
    gold = torch.full((len(xs), n), -100, device="cuda", dtype=torch.long)
    for j, x in enumerate(xs):
        gold[j, -len(x["target"]) :] = torch.tensor(x["target"], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = e.net(
            input_ids=a,
            attention_mask=mask,
            position_ids=pos,
            logits_to_keep=n,
            use_cache=False,
        ).logits.float()
    return z, gold


def capture(data):
    assert sys.argv[1].startswith('capture')
    write(e.O/'setup.json',dict(stage=sys.argv[1],bs=16,train=48,dev=192,steps=0,seed=e.SEED,
          entry=digest(__file__),skill=digest('skill.py'),base=e.WEIGHT))
    e.infer(data,'parent_train',limit=48,bs=16)
    dev=rows(e.D/'dev.jsonl')
    assert len(dev)==140 and all(e.op.ids(e.tok,r['public'])==r['prompt'] for r in dev)
    e.infer(dev,'parent_dev',limit=192,bs=16)
    e.audit(e.START,True)
    write(e.O/'done.json',dict(steps=0,hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))

LR=2e-5

def train_step(tag,xs,opt,pars,beta,check):
    e.net.train() # enables checkpointing. Same mode before and after, no dropout.
    assert e.net.is_gradient_checkpointing
    assert all(m.p==0 for m in e.net.modules() if isinstance(m,torch.nn.Dropout))
    opt.zero_grad(set_to_none=True)
    z,y=forward(xs)
    loc=torch.tensor([y.shape[1]-len(v['target'])+v['k'] for v in xs],device=z.device)
    if check:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            # Full forward with last response token appended, same left padding.
            ps=[x['prompt']+x['target'] for x in xs]
            a,m=e.pack(ps)
            alt=e.net(input_ids=a,attention_mask=m,position_ids=(m.cumsum(1)-1).clamp_min(0),
                      logits_to_keep=y.shape[1]+1,use_cache=False).logits[:,:-1].float()
            delta=float((alt-z).abs()[y.ne(-100)].max())
            assert delta<2.5,delta
            del alt
    z.retain_grad()
    loss,ce,gap=objective(z,y,loc,beta)
    loss.backward()
    err=gradcheck(z,y,loc,beta,gap)
    assert all(p.grad is None for p in e.net.parameters() if not p.requires_grad)
    norm=float(torch.nn.utils.clip_grad_norm_(pars,1.))
    assert math.isfinite(norm) and norm>0
    opt.step()
    rec=dict(tag=tag,lr=opt.param_groups[0]['lr'],batch=[v['i'] for v in xs],ce=ce.item(),
       loss=loss.item(),paired=gap.detach().tolist(),beta=beta,grad_norm=norm,err=err,
       direct=z.grad.norm(dim=-1).tolist(),labels=y.tolist(),loc=loc.tolist(),
       count=int(y.ne(-100).sum()),shift=delta if check else None)
    if check:
        with torch.no_grad():
            z1,y1=forward(xs)
            assert torch.equal(y,y1)
            rec['after'],rec['ce_after'],g1=objective(z1,y,loc,beta)
            rec.update(after=rec['after'].item(),ce_after=rec['ce_after'].item(),paired_after=g1.tolist())
    add(e.O/'steps.jsonl',rec)
    print('STEP',tag,rec['batch'],rec['loss'],norm,flush=True)

def run():
    e.load()
    stage=sys.argv[1]
    data,pairs=matched(e)
    if stage.startswith('capture'):return capture(data)
    smoke=stage.startswith('smoke')
    assert smoke or stage.startswith('fit')
    source=Path('../capture01/result')
    parent=source/'parent_train.jsonl'
    assert digest(parent)==read(source/'done.json')['hashes'][parent.name]
    assert read(source/'config.json')['input']==digest(e.D/'manifest.json')
    baseline=rows(parent)
    assert all(len(t['tokens'])<=48 for t in baseline)
    dev=rows(e.D/'dev.jsonl')
    assert all(e.op.ids(e.tok,r['public'])==r['prompt'] for r in dev)
    arms=['live'] if smoke else ['live','frozen','once','plain']
    write(e.O/'setup.json',dict(stage=stage,bs=16,train=48,dev=192,seed=e.SEED,lr=LR,
        entry=digest(__file__),skill=digest('skill.py'),base=e.WEIGHT,source=digest(parent),arms=arms))
    static=[select(data,pairs,baseline,k) for k in range(3)]
    pooled=sum(static,[])
    random.Random(1216).shuffle(pooled)
    for arm in arms:
        e.net.zero_grad(set_to_none=True)
        e.restore(e.START)
        pars=[p for n,p in e.net.named_parameters() if p.requires_grad]
        assert len(pars)==392 and all(p.dtype==torch.float32 for p in pars)
        opt=torch.optim.AdamW(pars,lr=LR,weight_decay=0.)
        beta=0. if arm=='plain' else .25
        current=baseline
        for k in range(1 if smoke else 3):
            tag=arm+str(k+1)
            if arm=='once':group=pooled[24*k:24*(k+1)]
            elif arm=='frozen':group=static[k]
            else:group=select(data,pairs,current,k)
            if smoke:group=group[:4]
            xs=examples(e.tok,data,group)
            write(e.O/(tag+'_pairs.json'),group)
            write(e.O/(tag+'_examples.json'),xs)
            for j in range(0,len(xs),8):
                train_step(tag,xs[j:j+8],opt,pars,beta,k==0 and j==0)
            step=1 if smoke else 6*(k+1)
            assert all(int(opt.state[p]['step'])==step for p in pars)
            changes=e.audit(e.START)
            assert len(changes)==196
            folder=e.O/tag
            e.net.save_pretrained(folder,selected_adapters=['default'])
            write(e.O/(tag+'_receipt.json'),dict(steps=step,sha=digest(folder/e.W),
                effective=math.sqrt(sum(v*v for v in changes)),frozen_equal=True))
            if smoke:
                train=[r for r in data if r['i'] in {x['i'] for x in xs}]
                out=e.infer(train,'short_train',limit=48,bs=16)
                z=e.infer(dev[:16],'short_dev',limit=192,bs=16)
                write(e.O/'short_claims.json',[claim(r,t['content']) for r,t in zip(train+dev[:16],out+z,strict=True)])
            else:
                if k<2:
                    if arm in ['live','plain']:
                        current=e.infer(data,tag+'_train',limit=48,bs=16)
                    e.infer(dev[:32],tag+'_read',limit=48,bs=16)
                else:
                    e.infer(dev,tag+'_dev',limit=192,bs=16)
            e.audit(e.START)
        del opt
    write(e.O/'done.json',dict(smoke=smoke,hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))

if __name__=='__main__':run()
