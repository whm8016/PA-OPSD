"""Early divergence supervised on the student's own draft in dual-history contexts."""
import argparse,time
from pathlib import Path
import torch
from cf_public import init,ids,b,ROOT
from cf_train import op,data,write
from cf_credit import divergence
from cf_first import first_credit
from cf_loss import supervised
from cf_two_history import public

TRAIN='401ecb5a4255d372292aa8506d388d8fb992eb6311be5aacaed559211756bd08'
DEV='1bc54575660c76844180d16ebf27bb85ad5dfdbbff3b54ac3723fe5d49f809b3'
def prepare(tok):
    assert data.digest(Path('lesson.json'))==TRAIN and data.digest(Path('evaluation.json'))==DEV
    sysmsg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    def pack(z):
        chat=public(z,sysmsg)
        p=ids(tok,chat)
        return dict(id=z['id'],p=p,chat=chat)
    train=[]
    for item in data.read_json(Path('lesson.json')):
        r=pack(item['public'])
        def guide(phrase):
            s,u=r['chat']
            t=u['content']+'\n备课时已写好第一句。请按原文写出这一句，再自然地讲解。第一句如下：\n'+phrase
            return ids(tok,[s,dict(u,content=t)])
        v=tok.encode(item['ref'],add_special_tokens=False)
        r.update(g=guide(item['ref']),n=guide(item['foil']),ref=v)
        assert max(len(r['n']),len(r['g']))+max(24,len(v))<=32768
        assert r['g']!=r['n'] and len(r['p'])<min(len(r['g']),len(r['n']))
        train.append(r)
    test=[pack(x) for x in data.read_json(Path('evaluation.json'))]
    assert len(train)==320 and len(test)==240 and len(set(x['id'] for x in train+test))==560
    return train,test

def evaluate(test,out,tok,m):
    m.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(test),16):
            rows=test[i:i+16];pp=[r['p'] for r in rows]
            w=max(map(len,pp))
            assert w+48<=32768
            x=torch.tensor([[tok.eos_token_id]*(w-len(p))+p for p in pp],device='cuda')
            mask=torch.tensor([[0]*(w-len(p))+[1]*len(p) for p in pp],device='cuda')
            y=m.generate(x,attention_mask=mask,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
            for r,v in zip(rows,y[:,w:].tolist(),strict=True):
                write(out,dict(**r,tokens=v,content=tok.decode(v,skip_special_tokens=True)))
            print('readout',i+len(rows),flush=True)

def run(args):
    out=Path(args.name);out.mkdir()
    m,tok,rev=init()
    train,test=prepare(tok)
    if args.smoke:train=train[:8];test=test[:16]
    params=[p for p in m.parameters() if p.requires_grad]
    assert all('.lora_' in k for k,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    scale=.6 if args.method in ('first','fixed') else 0.
    data.write_json(out/'config.json',dict(args=vars(args),train=TRAIN,dev=DEV,ids=[r['id'] for r in train],base=rev,
        source={s:data.digest(Path(s+'.py')) for s in ['cf_choice','cf_first','cf_two_history','cf_credit','cf_train','cf_loss','cf_public']},
        params=sum(p.numel() for p in params),init=42,scale=scale,limit=24,dev_limit=48))
    for r in train:write(out/'inputs.jsonl',r)
    if args.method!='base':
        start=time.time()
        for i in range(0,len(train),4):
            batch=train[i:i+4]
            torch.manual_seed(args.seed+i)
            opt.zero_grad(set_to_none=True)
            if args.method=='sft':
                seqs=[r['ref'] for r in batch]
                m.train()
            else:seqs=b.sample(m,tok,[r['p'] for r in batch],24,args.method=='fixed')
            for j,(r,s) in enumerate(zip(batch,seqs,strict=True)):
                assert s
                with torch.no_grad(),m.disable_adapter():
                    g=op.logits(m,r['g'],s)
                    if j==0:prior=g.cpu()
                    if args.method!='sft':
                        n=op.logits(m,r['n'],s)
                        y,w,d=first_credit(g,n,scale)
                        del n
                    if args.smoke and j==0:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            f=m(input_ids=torch.tensor([r['g']+s[:-1]],device='cuda'),use_cache=False).logits[0,len(r['g'])-1:]
                        err=(f.float().softmax(-1)-g.float().softmax(-1)).abs().sum(-1)*.5
                        wrong=(f[1:].float()-g[:-1].float()).norm()/g[:-1].float().norm()
                        assert err.max()<.05 and wrong>.1
                        write(out/'alignment.jsonl',dict(tv_max=err.max().item(),wrong_offset=wrong.item()))
                    del g
                x=op.logits(m,r['p'],s);x.retain_grad()
                if j==0:old=x.detach().cpu()
                if args.method=='sft':loss,d=supervised(x,s)
                else:
                    assert not y.requires_grad
                    kl=divergence(x,y)
                    loss=kl.dot(w)
                    d['kl']=kl.detach()
                (loss/len(batch)).backward()
                grad=x.grad.float().norm(dim=-1)
                assert torch.isfinite(grad).all() and grad.max()>0
                with torch.no_grad():
                    pred=x.float().softmax(-1)
                    if args.method=='sft':pred[torch.arange(len(s)),torch.as_tensor(s,device=x.device)]-=1
                    else:pred-=y
                    if args.method=='sft':pred/=len(s)*len(batch)
                    else:pred*=w[:,None]/len(batch)
                    error=(x.grad.float()-pred).abs().max().item()
                    assert torch.allclose(x.grad.float(),pred,atol=1e-5,rtol=.009)
                write(out/'rollouts.jsonl',dict(id=r['id'],tokens=s,response=tok.decode(s),direct=grad.tolist(),loss=loss.item(),
                     err=error,**{k:t.tolist() for k,t in d.items()}))
                del x,loss,d,pred
                if args.method!='sft':del y,kl
            grad=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
            opt.step()
            r,s=batch[0],seqs[0]
            with torch.no_grad():
                with m.disable_adapter():assert torch.equal(prior,op.logits(m,r['g'],s).cpu())
                delta=(op.logits(m,r['p'],s).cpu().float()-old.float()).norm().item()
            assert grad>0 and delta>0
            write(out/'steps.jsonl',dict(step=i//4+1,n=len(batch),grad=grad,lr=opt.param_groups[0]['lr'],delta=delta,equal=True,nt=sum(map(len,seqs))))
            print(i+len(batch),round(time.time()-start,1),grad,delta,flush=True)
        norms=op.baseline.update_norms(m)
        assert all(x['frobenius']>0 for x in norms.values())
        m.eval();m.save_pretrained(out/'adapter')
        with torch.no_grad():
            a=op.logits(m,r['p'],s)
            m.load_adapter(out/'adapter',adapter_name='check')
            m.set_adapter('check');m.eval()
            assert torch.equal(a,op.logits(m,r['p'],s))
        data.write_json(out/'receipt.json',dict(steps=i//4+1,norms=norms,reload=True,sha=data.digest(out/'adapter/adapter_model.safetensors'),peak=torch.cuda.max_memory_allocated()))
    evaluate(test,out/'readout.jsonl',tok,m)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('method',choices=['base','first','plain','fixed','sft'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
