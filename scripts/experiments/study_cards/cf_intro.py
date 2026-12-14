"""Counterfactual OPD with teacher distribution corrected on verifiable old words."""
import argparse, json, re, time
from pathlib import Path
import torch
from cf_public import init, ids, devset, generate, prompt, b, ROOT, SELECT
from cf_train import records, op, data, write, PIN
from cf_credit import target, divergence
from cf_loss import supervised
LEADS='e32dac4b3f9759e0ab2f30b1bd2ad0b83cdd543a15b3e55276c1e48c99c6e8d3'
CASES='ed34cb2e13c4c25c117b5bb16fd5899cee9db97196294f99fc338bbe95fcf6b5'
GEN='还记得你答对的那道题吗？'

def prepare(tok):
    assert data.digest(Path('leads.json'))==LEADS
    rows={r['id']:r for r in records(tok)}
    out=[]
    for lead in data.read_json(Path('leads.json')):
        rec=rows[lead['id']]
        full=tok.decode(rec['p'])
        assert tok.encode(full,add_special_tokens=False)==rec['p']
        past=full.split('学生之前答对的旧题\n')[1].split('\n教学方法')[0].split('知识点:')[0]
        def note(s):
            assert full.count('只写约120字反馈。')==1
            return tok.encode(full.replace('只写约120字反馈。','只写约120字反馈。\n备课时已写好第一句。请按原文写出这一句，再自然地讲解。第一句如下：\n'+s),add_special_tokens=False)
        def encode(t):return tok.encode(t,add_special_tokens=False)
        s=lead['intro']
        support=sorted(t for t in (set(encode(s))&set(encode(past)))-set(encode(GEN))
                       if re.search('[0-9A-Za-z一-鿿]',tok.decode([t])))
        out.append(dict(id=lead['id'],p=rec['p'],g=note(s),n=note(GEN),ref=encode(s),
                        allow=support,words=[tok.decode([i]) for i in support]))
    assert len(out)==154 and len({r['id'] for r in out})==154
    return out

def xes(path,out,tok,m,limit=48):
    assert data.digest(Path(path))==CASES
    sysmsg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    dataset=data.read_json(Path(path))
    if 'smoke' in str(out):dataset=dataset[:4]
    m.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(dataset),12):
            batch=dataset[i:i+12]
            pp=[ids(tok,prompt(x['now'],x['old'],'Transfer Deficit',sysmsg)) for x in batch]
            width=max(map(len,pp))
            x=torch.tensor([[tok.eos_token_id]*(width-len(p))+p for p in pp],device='cuda')
            mask=torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in pp],device='cuda')
            seq=m.generate(x,attention_mask=mask,max_new_tokens=limit,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
            for r,p,s in zip(batch,pp,seq[:,width:].tolist(),strict=True):
                write(out,dict(id=r['id'],prompt=p,tokens=s,content=tok.decode(s,skip_special_tokens=True)))
    print('xes',len(dataset),flush=True)

def run(args):
    out=Path(args.name);out.mkdir()
    m,tok,rev=init()
    train=prepare(tok)
    test=[r for r in devset() if r['selected']]
    assert len(test)==79 and not {x['id'].split('||')[0] for x in test}&{x['id'].split('||')[0] for x in train}
    if args.smoke:train=train[:8];test=test[:4]
    params=[p for p in m.parameters() if p.requires_grad]
    assert all('.lora_' in k for k,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    scale=12 if args.method in ('signed','fixed') else 0
    data.write_json(out/'config.json',dict(args=vars(args),train=PIN,leads=LEADS,cases=CASES,ids=[r['id'] for r in train],dev=b.DEV,selector=SELECT,base=rev,
        source={s:data.digest(Path(s+'.py')) for s in ['cf_intro','cf_credit','cf_train','cf_loss','cf_public']},
        params=sum(p.numel() for p in params),init=42,scale=scale,limit=32,dev_limit=192))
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
            else:seqs=b.sample(m,tok,[r['p'] for r in batch],32,args.method=='fixed')
            for j,(r,s) in enumerate(zip(batch,seqs,strict=True)):
                assert s
                with torch.no_grad(),m.disable_adapter():
                    g=op.logits(m,r['g'],s)
                    if j==0:prior=g.cpu()
                    if args.method!='sft':
                        n=op.logits(m,r['n'],s)
                        y,d=target(g,n,r['allow'],scale)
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
                    loss=kl.mean()
                    d['kl']=kl.detach()
                (loss/len(batch)).backward()
                grad=x.grad.float().norm(dim=-1)
                assert torch.isfinite(grad).all() and grad.max()>0
                with torch.no_grad():
                    pred=x.float().softmax(-1)
                    if args.method=='sft':pred[torch.arange(len(s)),torch.as_tensor(s,device=x.device)]-=1
                    else:pred-=y
                    pred/=len(s)*len(batch)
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
    xes('cases.json',out/'xes.jsonl',tok,m)
    if args.method!='base' or args.smoke:
        generate(m,tok,test,out/'public.jsonl')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('method',choices=['base','signed','plain','fixed','sft'])
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke',action='store_true')
    run(p.parse_args())
