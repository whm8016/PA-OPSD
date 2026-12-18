"""Keep the learner's entire history, restart the frozen supervisor only at a role boundary."""
from pathlib import Path
import torch
import cf_math as core
from cf_execute import adjust
from cf_math_clean import public
from cf_train import b,op,data,init,ids,write
from cf_choice import evaluate
from cf_credit import divergence
import time

def boundary(tokens,mark):
    """Return first token *after* a unique complete field label. No oracle text."""
    hits=[i+len(mark) for i in range(len(tokens)-len(mark)+1) if tokens[i:i+len(mark)]==mark]
    return hits[0] if len(hits)==1 and hits[0]<len(tokens) else None

def prepare(tok):
    core.public=public
    tr,ev=core.prepare(tok)
    key=data.read_json(Path('train_key.json'))
    mark=tok.encode('本题：',add_special_tokens=False)
    for r,z in zip(tr,data.read_json(Path('train.json')),strict=True):
        assert r['id']==z['id']
        e=key[z['id']]['now']
        label='本题：'
        msg=[r['chat'][0],dict(role='user',content='当前错题：'+z['now']+
            '\n列出能求出所问数量的完整算式。只写一行，不写等号、得数或解释。只用数字、小数点、半角括号和+-*/。用“本题：”开头。'+
            '\n备课稿如下，请依照它输出这行算式。\n'+label+e)]
        assert z['old'] not in msg[1]['content']
        r.update(isolated=ids(tok,msg)+mark,mark=mark)
        k=boundary(r['ref'],mark)
        assert k and tok.decode(r['ref'][k:-1])==e
    return tr,ev

def train(m,tok,tr,args,out):
    params=[p for p in m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==20185088
    assert all('.lora_' in k for k,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=0)
    start=time.time()
    for i in range(0,len(tr),4):
        batch=tr[i:i+4]
        torch.manual_seed(args.seed+i)
        opt.zero_grad(set_to_none=True)
        seqs=b.sample(m,tok,[r['p'] for r in batch],args.limit,args.method=='fixed')
        for j,(r,s) in enumerate(zip(batch,seqs,strict=True)):
            k=boundary(s,r['mark'])
            with torch.no_grad(),m.disable_adapter():
                full=op.logits(m,r['g'],s)
                if j==0:before=full.cpu()
                y=full.float().softmax(-1)
                delta=[]
                if k is not None and args.policy=='isolate':
                    iso=op.logits(m,r['isolated'],s[k:])
                    if args.smoke:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            ref=m(input_ids=torch.tensor([r['isolated']+s[k:-1]],device='cuda'),use_cache=False).logits[0,len(r['isolated'])-1:]
                        dist=(ref.float().softmax(-1)-iso.float().softmax(-1)).abs().sum(-1)*.5
                        assert dist.max()<.05
                        write(out/'alignment.jsonl',dict(id=r['id'],tv=dist.max().item(),count=len(dist)))
                        del ref
                    alt=iso.float().softmax(-1)
                    delta=(.5*(alt-y[k:]).abs().sum(-1)).tolist()
                    y[k:]=torch.lerp(y[k:],alt,args.scale)
                    del iso,alt
                assert not y.requires_grad and torch.allclose(y.sum(-1),torch.ones(len(s),device=y.device),atol=1e-5)
                extra={}
                if args.policy in ('execute','shuffle'):
                    y,extra=adjust(y,s,tok,r['ref'],args.seed+i+j if args.policy=='shuffle' else None)
                    if args.smoke and j==0:
                        with torch.autocast('cuda',dtype=torch.bfloat16):
                            ref=m(input_ids=torch.tensor([r['g']+s[:-1]],device='cuda'),use_cache=False).logits[0,len(r['g'])-1:]
                        dist=(ref.float().softmax(-1)-full.float().softmax(-1)).abs().sum(-1)*.5
                        assert dist.max()<.05
                        write(out/'alignment.jsonl',dict(id=r['id'],tv=dist.max().item(),count=len(dist)))
                        del ref
                del full
            x=op.logits(m,r['p'],s);x.retain_grad()
            if j==0:old=x.detach().cpu()
            kl=divergence(x,y);loss=kl.mean()
            (loss/len(batch)).backward()
            with torch.no_grad():
                grad=x.grad.float().norm(dim=-1)
                assert torch.isfinite(grad).all() and grad.max()>0
                expected=(x.float().softmax(-1)-y)/(len(s)*len(batch))
                err=(x.grad.float()-expected).abs().max().item()
                assert torch.allclose(expected,x.grad.float(),atol=1e-5,rtol=.009)
            write(out/'rollouts.jsonl',dict(id=r['id'],tokens=s,draft=tok.decode(s),loss=loss.item(),grad=grad.tolist(),
                err=err,kl=kl.detach().tolist(),start=k,teacher_tv=delta,**extra))
            del loss,kl,x,y,expected
        norm=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
        opt.step()
        r,s=batch[0],seqs[0]
        with torch.no_grad():
            with m.disable_adapter():assert torch.equal(before,op.logits(m,r['g'],s).cpu())
            change=(op.logits(m,r['p'],s).cpu().float()-old.float()).norm().item()
        assert norm>0 and change>0
        write(out/'steps.jsonl',dict(step=i//4+1,n=len(batch),nt=sum(map(len,seqs)),grad=norm,delta=change,lr=opt.param_groups[0]['lr'],frozen=True))
        print(i+len(batch),round(time.time()-start,1),norm,change,flush=True)
    norms=op.baseline.update_norms(m)
    assert all(v['frobenius']>0 for v in norms.values())
    m.eval();m.save_pretrained(out/'adapter')
    with torch.no_grad():
        a=op.logits(m,r['p'],s)
        m.load_adapter(out/'adapter',adapter_name='check')
        m.set_adapter('check');m.eval()
        assert torch.equal(a,op.logits(m,r['p'],s))
    data.write_json(out/'receipt.json',dict(steps=i//4+1,norms=norms,reload=True,sha=data.digest(out/'adapter/adapter_model.safetensors'),peak=torch.cuda.max_memory_allocated()))
def run(args):
    assert args.method in ('plain','fixed') and 0<=args.scale<=1
    out=Path(args.name);out.mkdir()
    m,tok,rev=init()
    tr,ev=prepare(tok)
    if args.smoke:tr=tr[:8];ev=ev[:16]
    data.write_json(out/'config.json',dict(base=rev,pins=core.PINS,args=vars(args),init=42,eval_limit=48,
        source={s:data.digest(Path(s+'.py')) for s in ('cf_math','cf_math_clean','cf_arithmetic','cf_execute')},params=sum(p.numel() for p in m.parameters() if p.requires_grad)))
    for r in tr:write(out/'inputs.jsonl',r)
    train(m,tok,tr,args,out)
    evaluate(ev,out/'readout.jsonl',tok,m)
if __name__=='__main__':
    p=core.parser()
    p.add_argument('--policy',choices=['isolate','execute','shuffle'],required=True)
    run(p.parse_args())
