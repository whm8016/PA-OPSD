"""Full-response paired privileged OPD. Run as a script beside cf_public.py."""
import argparse,json,random,time
from pathlib import Path
import torch
from cf_public import b,ids,devset,public,prompt,init,generate,ROOT,SELECT
from cf_loss import objective,supervised
op=b.op
data=b.data
PIN='28a0fc1f4969ff8e2ea7f71be59ac9d21fc1c28d7bf383a0829fa8165f61989c'

def records(tok,method):
    assert data.digest(ROOT/'packet/train.jsonl')==b.TRAIN
    assert data.digest(Path('train.jsonl'))==PIN
    source=b.packet_rows(ROOT/'packet','train')
    rows=[]
    for item in data.read_jsonl(Path('train.jsonl')):
        r=source[item['index']]
        assert r['id']==item['id']
        msg=public(r,item['k'])
        sys,u=msg
        v=item['solution'] if method=='solution' else item['education']
        private=[sys,dict(u,content=u['content']+'\n备课参考（仅供理解，按教学要求接着已有文字引导学生，不提备课）：\n'+v)]
        p=ids(tok,msg)
        g=ids(tok,private)
        ref=tok.encode(item['gold'] if method=='gold' else item['education'],add_special_tokens=False)+[tok.eos_token_id]
        assert len(p)<len(g) and len(g)+max(192,len(ref))<=32768
        rows.append(dict(id=item['id'],p=p,g=g,ref=ref))
    assert len(rows)==44
    return rows

def write(f,x):
    with f.open('a',encoding='utf8') as stream:
        print(json.dumps(x,ensure_ascii=False),file=stream)
def score(m,x,s,r,method):
    if method in ('gold','demo'):return supervised(x,s)
    with torch.no_grad(),m.disable_adapter():
        y=op.logits(m,r['g'],s).float().log_softmax(-1)
    assert not y.requires_grad
    kl=(y.exp()*(y-x.float().log_softmax(-1))).sum(-1)
    return kl.mean(),dict(kl=kl.detach(),weight=torch.ones_like(kl))
def run(args):
    out=Path(args.name);out.mkdir()
    m,tok,rev=init()
    train=records(tok,args.method)
    all_dev=devset()
    assert not {r['id'].split('||')[0] for r in train}&{r['id'].split('||')[0] for r in all_dev}
    size=args.batch
    if args.smoke:train=train[:2*size]
    params=[p for p in m.parameters() if p.requires_grad]
    assert all('.lora_' in k for k,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0)
    data.write_json(out/'config.json',dict(args=vars(args),train=PIN,ids=[r['id'] for r in train],dev=b.DEV,selector=SELECT,base=rev,
        source={s:data.digest(Path(s+'.py')) for s in ['cf_real44','cf_public','cf_loss']},params=sum(p.numel() for p in params),
        steps=(len(train)+size-1)//size,limit=192,accum=size,init=42))
    for r in train:write(out/'inputs.jsonl',r)
    start=time.time()
    count=0
    total=0
    for i in range(0,len(train),size):
        batch=train[i:i+size]
        torch.manual_seed(args.seed+i)
        opt.zero_grad(set_to_none=True)
        if args.method in ('gold','demo','offline'):
            seqs=[r['ref'] for r in batch]
            m.train()
        else:
            seqs=b.sample(m,tok,[r['p'] for r in batch],args.limit,False)
        used=0
        for j,(r,s) in enumerate(zip(batch,seqs,strict=True)):
            assert s
            if j==0:
                with torch.no_grad(),m.disable_adapter():
                    before=op.logits(m,r['g'],s).cpu()
            x=op.logits(m,r['p'],s)
            x.retain_grad()
            if j==0:student=x.detach().cpu()
            loss,parts=score(m,x,s,r,args.method)
            (loss/len(batch)).backward()
            direct=x.grad.float().norm(dim=-1)
            assert torch.isfinite(direct).all() and direct.max()>0
            if args.smoke and args.method not in ('gold','demo'):
                with torch.no_grad(),m.disable_adapter():
                    y=op.logits(m,r['g'],s)
                    w=parts['weight']
                    expected=(x.float().softmax(-1)-y.float().softmax(-1))*(w/w.sum())[:,None]/len(batch)
                    err=(x.grad.float()-expected).abs().max().item()
                    assert torch.allclose(x.grad.float(),expected,atol=1e-5,rtol=.009),err
                    if j==0:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            full=m(input_ids=torch.tensor([r['g']+s[:-1]],device='cuda'),use_cache=False).logits[0]
                        u=full[len(r['g'])-1:]
                        rel=(u.float()-y.float()).norm()/y.float().norm()
                        tv=(u.float().softmax(-1)-y.float().softmax(-1)).abs().sum(-1)*.5
                        write(out/'alignment.jsonl',dict(relative=rel.item(),tv_max=tv.max().item(),wrong_offset=(u[1:].float()-y[:-1].float()).norm().item()/y[:-1].float().norm().item()))
                        assert rel<.01 and tv.max()<.05
                        del u,tv
                        del full
                    del expected,y
            elif args.smoke:
                with torch.no_grad():
                    expected=x.float().softmax(-1)
                    expected[torch.arange(len(s)),torch.tensor(s,device=x.device)]-=1
                    expected/=len(s)*len(batch)
                    err=(x.grad.float()-expected).abs().max().item()
                    assert torch.allclose(x.grad.float(),expected,atol=1e-5,rtol=.009)
                    del expected
            else:err=None
            v={k:t.tolist() for k,t in parts.items()}
            used+=sum(v.get('valid',[]))
            total+=len(s)
            write(out/'rollouts.jsonl',dict(id=r['id'],tokens=s,response=tok.decode(s),loss=loss.item(),direct=direct.tolist(),err=err,**v))
            del x,parts,loss
        grad=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
        opt.step()
        count+=used
        r,s=batch[0],seqs[0]
        with torch.no_grad():
            with m.disable_adapter():assert torch.equal(before,op.logits(m,r['g'],s).cpu())
            delta=(op.logits(m,r['p'],s).cpu().float()-student.float()).norm().item()
        assert grad>0 and delta>0
        write(out/'steps.jsonl',dict(step=i//size+1,n=len(batch),grad=grad,lr=opt.param_groups[0]['lr'],delta=delta,equal=True,gate=used,nt=sum(map(len,seqs))))
        print(i+len(batch),round(time.time()-start,1),grad,delta,count,total,flush=True)
    norms=op.baseline.update_norms(m)
    assert any(x['frobenius']>0 for x in norms.values())
    m.eval();m.save_pretrained(out/'adapter')
    with torch.no_grad():
        a=op.logits(m,r['p'],s)
        m.load_adapter(out/'adapter',adapter_name='check')
        m.set_adapter('check');m.eval()
        assert torch.equal(a,op.logits(m,r['p'],s))
    data.write_json(out/'receipt.json',dict(steps=i//size+1,norms=norms,reload=True,sha=data.digest(out/'adapter/adapter_model.safetensors'),
         valid=count,tokens=total,peak=torch.cuda.max_memory_allocated()))
    (out/'generate').mkdir()
    if args.smoke:all_dev=[r for sel in [True,False] for r in [x for x in all_dev if bool(x['selected'])==sel][:2]]
    generate(m,tok,all_dev,out/'generate/responses.jsonl')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('method',choices=['solution','education','gold','demo','offline'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=int,default=96)
    p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
