"""Train on paired earlier-correct/current-wrong examples. Evaluation keys stay off GPU."""
import argparse,time
from pathlib import Path
import torch
from cf_regret import weights
from cf_choice import evaluate
from cf_train import data,b,op,ids,generate,write,init,devset,teacher
from cf_credit import divergence
from cf_loss import supervised

PINS={'train.json':'8decf89e5f31c8bf5c2400b0ae60020dbe6a55786e91ffcd586c1df5da33fb80',
      'train_key.json':'5e9048a4ec7c4aa0a0dc5a58c16b75920f1f1637d797f56f78cd3a854dcf002d',
      'eval.json':'5e235a746077518ff0a0f8848998f2601e31c7abdffb258539b0c9573276e81c'}
def public(z):
    assert set(z)=={'id','old','now'}
    return [dict(role='system',content='你是小学数学导师，先核对两题的数量关系，再准备引导学生。'),
        dict(role='user',content='学生答对的旧题：'+z['old']+'\n当前错题：'+z['now']+
        '\n请分别列出能求出各自所问数量的完整算式。注意条件变化，不要把旧题数字套到本题。只写两行，不写等号、得数或解释。每行冒号后只用数字、小数点、半角括号和+-*/。\n旧题：算式\n本题：算式')]

def guide(msg,solution):
    s,u=msg
    return [s,dict(u,content=u['content']+'\n备课稿如下，请依照它输出两行算式。\n'+solution)]
def prepare(tok):
    assert all(data.digest(Path(f))==v for f,v in PINS.items())
    key=data.read_json(Path('train_key.json'))
    def pack(z):
        c=public(z)
        return dict(id=z['id'],chat=c,p=ids(tok,c))
    train=[]
    for x in data.read_json(Path('train.json')):
        r=pack(x);k=key[x['id']]
        s='旧题：'+k['old']+'\n本题：'+k['now']
        r.update(g=ids(tok,guide(r['chat'],s)),ref=tok.encode(s,add_special_tokens=False)+[tok.eos_token_id])
        assert len(r['ref'])<=48
        train.append(r)
    test=[pack(z) for z in data.read_json(Path('eval.json'))]
    assert len(train)==122 and len(test)==128 and len({x['id'] for x in train+test})==250
    return train,test
def optimize(m,tok,train,out,args,guide_fn):
    params=[p for p in m.parameters() if p.requires_grad]
    assert all('.lora_' in k for k,p in m.named_parameters() if p.requires_grad)
    assert sum(p.numel() for p in params)==20185088
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0)
    start=time.time()
    for i in range(0,len(train),4):
        batch=train[i:i+4]
        torch.manual_seed(args.seed+i)
        opt.zero_grad(set_to_none=True)
        if args.method=='sft':
            seqs=[r['ref'] for r in batch]
            m.train()
        else:seqs=b.sample(m,tok,[r['p'] for r in batch],args.limit,args.method=='fixed')
        for j,(r,s) in enumerate(zip(batch,seqs,strict=True)):
            assert s
            draft=tok.decode(s,skip_special_tokens=True)
            alt=ids(tok,guide_fn(r['chat'],draft))
            assert max(len(r['g']),len(alt),len(r['p']))+len(s)<=32768
            with torch.no_grad(),m.disable_adapter():
                g=op.logits(m,r['g'],s)
                if j==0:before=g.cpu()
                if args.method!='sft':
                    q=op.logits(m,alt,s)
                    y,w,meta=weights(g,q,s,args.method,args.scale)
                    del q
                if args.smoke and j==0:
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        full=m(input_ids=torch.tensor([r['g']+s[:-1]],device='cuda'),use_cache=False).logits[0,len(r['g'])-1:]
                    diff=(full.float().softmax(-1)-g.float().softmax(-1)).abs().sum(-1)*.5
                    assert diff.max()<.05
                    write(out/'alignment.jsonl',dict(tv=diff.max().item(),n=len(s)))
                    del full
                del g
            x=op.logits(m,r['p'],s);x.retain_grad()
            if j==0:old=x.detach().cpu()
            if args.method=='sft':loss,meta=supervised(x,s)
            else:
                assert not y.requires_grad and not w.requires_grad
                kl=divergence(x,y)
                loss=kl.dot(w);meta['kl']=kl.detach()
            (loss/len(batch)).backward()
            grad=x.grad.float().norm(dim=-1)
            assert torch.isfinite(grad).all() and grad.max()>0
            with torch.no_grad():
                expected=x.float().softmax(-1)
                if args.method=='sft':
                    expected[torch.arange(len(s),device=x.device),torch.tensor(s,device=x.device)]-=1
                    expected/=len(s)*len(batch)
                else:expected=(expected-y)*w[:,None]/len(batch)
                err=(expected-x.grad.float()).abs().max().item()
                assert torch.allclose(expected,x.grad.float(),atol=1e-5,rtol=.009)
            write(out/'rollouts.jsonl',dict(id=r['id'],tokens=s,draft=draft,neg=alt,loss=loss.item(),grad=grad.tolist(),
                err=err,**{k:v.tolist() for k,v in meta.items()}))
            del x,expected,loss,meta
            if args.method!='sft':del y,kl
        norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
        opt.step()
        r,s=batch[0],seqs[0]
        with torch.no_grad():
            with m.disable_adapter():assert torch.equal(before,op.logits(m,r['g'],s).cpu())
            delta=(op.logits(m,r['p'],s).float().cpu()-old.float()).norm().item()
        assert norm>0 and delta>0
        write(out/'steps.jsonl',dict(step=i//4+1,n=len(batch),nt=sum(map(len,seqs)),grad=norm,delta=delta,lr=opt.param_groups[0]['lr'],frozen=True))
        print(i+len(batch),round(time.time()-start,1),norm,delta,flush=True)
    norms=op.baseline.update_norms(m)
    assert all(n['frobenius']>0 for n in norms.values())
    m.eval();m.save_pretrained(out/'adapter')
    with torch.no_grad():
        prior=op.logits(m,r['p'],s)
        m.load_adapter(out/'adapter',adapter_name='check')
        m.set_adapter('check');m.eval()
        assert torch.equal(prior,op.logits(m,r['p'],s))
    data.write_json(out/'receipt.json',dict(steps=i//4+1,norms=norms,reload=True,sha=data.digest(out/'adapter/adapter_model.safetensors'),peak=torch.cuda.max_memory_allocated()))
def run(args):
    out=Path(args.name);out.mkdir()
    m,tok,rev=init()
    tr,test=prepare(tok)
    if args.smoke:tr=tr[:8];test=test[:16]
    data.write_json(out/'config.json',dict(base=rev,pins=PINS,args=vars(args),init=42,eval_limit=48,
        source={s:data.digest(Path(s+'.py')) for s in ('cf_math','cf_regret')},params=sum(p.numel() for p in m.parameters() if p.requires_grad)))
    for r in tr:write(out/'inputs.jsonl',r)
    if args.method!='base':optimize(m,tok,tr,out,args,guide)
    evaluate(test,out/'readout.jsonl',tok,m)
def parser():
    p=argparse.ArgumentParser()
    p.add_argument('name');p.add_argument('method',choices=['base','plain','error','fork','fixed','sft'])
    p.add_argument('--smoke',action='store_true');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--limit',type=int,default=40);p.add_argument('--lr',type=float,default=5e-5)
    p.add_argument('--scale',type=float,default=.5)
    return p
if __name__=='__main__':run(parser().parse_args())
