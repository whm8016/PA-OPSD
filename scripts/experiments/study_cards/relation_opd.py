"""Counterfactual revision of a Chinese opening, using a shared sampled draft."""
import argparse,json,re,hashlib,random
from pathlib import Path
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer
from . import evidence_policy as e
from .content_opsd import ids
from .bridge_opd import op,data
PIN='5d7949d12dfcd21da13a02498079646767ca78ea59d93e1c2a6cef0a5d9ca861'

def msg(x,priv=False,hide=False):
    def clean(s):
        if hide:s=s.split('\n知识点:')[0]
        return re.sub(r'question_\d+-image_\d+', '[图]',s)
    text='当前错题\n'+clean(x['c'])+'\n曾做对的旧题\n'+clean(x['h'])
    text+='\n能否借旧题引导当前题？须能说出两题共用的具体数学关系或关键步骤。只有大类或情境相似不算。先拟方案，N直接讲，Y回忆旧题。复核后写第一句，直接讲以“先”开头，引用以“还记得”开头。'
    if priv:
        text+='\n备课审阅结论（修正草稿时以此为准）：'+('可以类比，必须以“还记得”开头。' if x['y'] else '不能类比，必须以“先”开头。')
    return [dict(role='system',content='你是小学数学导师。草稿可能有错，独立核实再回复。'),dict(role='user',content=text)]

def transition(s,t,keep):
    # Softmax of difference of logits = normalized likelihood ratio.
    def change(v):
        a,b=v.reshape(-1,2,2).unbind(1)
        return (a-b)/2
    d=change(s); p=change(t.log()).softmax(-1)
    v=F.kl_div(d.log_softmax(-1),p,reduction='none').sum(1)
    return (v*keep).sum()/keep.sum().clamp_min(1)

def main(args):
    root=args.out;root.mkdir();e.root=root
    assert data.digest(Path('bundle.json'))==PIN
    bundle=data.read_json(Path('bundle.json'))
    train,groups,dev=[bundle[k] for k in ['train','groups','dev']]
    assert len(train)==560 and len(dev)==173
    base=op.verified_base(Path('pin'),args.model)
    tok=e.tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    def letters(s):
        assert all(len(enc(i))==1 and tok.decode(enc(i))==i for i in s)
        return [enc(i)[0] for i in s]
    plan,word=letters('NY'),letters(['先','还记得'])
    for p,words,alphabet in [('草稿：','NY',plan),('反馈：',['先','还记得'],word)]:
        for w,j in zip(words,alphabet):assert enc(p+w)==enc(p)+[j]
    def prefix(x,priv=False,hide=False):return ids(tok,msg(x,priv,hide))+enc('草稿：')
    suffix=enc('\n核实两题关系后，给学生的反馈：')
    def ext(p,j):return p+[plan[j]]+suffix
    def logits(ps,final=False):
        e.alphabet=word if final else plan
        return e.logits(ps)
    model=e.model=op.baseline.new_student(args.model)
    e.reduce_mlp_peak(model,training_only=True)
    for m in model.modules():
        if isinstance(m,torch.nn.Dropout):m.p=0.
    params=[p for p in model.parameters() if p.requires_grad]
    assert not any(v['frobenius'] for v in op.baseline.update_norms(model).values())
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0)
    if args.smoke:groups=groups[:8];dev=dev[:4]
    e.save('config.json',dict(method=args.method,seed=args.seed,groups=groups,model=str(args.model),base=base['base_revision'],bundle=PIN,code=data.digest(Path(__file__)),dependency=data.digest(Path(e.__file__)),plan=plan,word=word,suffix=suffix,lr=5e-5,opening=enc('还记得'),params=sum(p.numel() for p in params)))
    @torch.no_grad()
    def test(name,hide=False):
        model.eval()
        for i in range(0,len(dev),4):
            rows=dev[i:i+4]; ps=[prefix(x,hide=hide) for x in rows]
            a=logits(ps).softmax(-1)[:,1]
            v=logits([ext(p,j) for p in ps for j in [0,1]],True).softmax(-1)[:,1].reshape(-1,2)
            for r,p,f,(n,y) in zip(rows,ps,a.tolist(),v.tolist()):
                e.add(name+'.jsonl',dict(pair=r['pair'],prompt=p,first=f,n=n,y=y,score=(1-f)*n+f*y,greedy=y if f>.5 else n))
        print('eval',name,len(dev),flush=True)
    if args.smoke or (args.method=='cross' and args.seed==42):test('base')
    model.train()
    for i in range(0,len(groups),4):
        block=groups[i:i+4]
        rows=[train[j] for ij in block for j in ij]
        ps=[prefix(x) for x in rows];ts=[prefix(x,True) for x in rows]
        keep=torch.tensor([int(train[a]['c']==train[b]['c']) for a,b in block],device='cuda')
        gold=torch.tensor([r['y'] for r in rows],device='cuda')
        with torch.no_grad():
            with model.disable_adapter():frozen=logits(ps)
            policy=frozen if args.method=='fixed' else logits(ps)
            torch.manual_seed(i+args.seed)
            draft=torch.multinomial(policy.softmax(-1),1).flatten()
            if args.method=='sft':draft=gold
            elif args.method!='independent':
                draft=torch.where(keep.repeat_interleave(2).bool(),draft[::2].repeat_interleave(2),draft)
            v=[ext(p,j) for p,j in zip(ps,draft.tolist())]
            tv=[ext(t,j) for t,j in zip(ts,draft.tolist())]
            with model.disable_adapter():
                teacher=logits(tv,True)
                if args.smoke: neutral=logits(v,True)
            hard=F.one_hot(gold,2).float()
            target=hard if args.method in ('sft','hard') else .8*teacher.softmax(-1)+.2*hard
            # If the teacher is unsure, enforce a minimum correct-label mass.
            if args.method not in ('sft','hard'):
                prob=(target*hard).sum(1,keepdim=True).clamp(.8,.98)
                target=hard*prob+(1-hard)*(1-prob)
        if args.method=='smooth':target=hard*.8+.1
        opt.zero_grad()
        first=logits(ps);first.retain_grad()
        ce=F.cross_entropy(first,gold)
        (.35*ce).backward()
        z=logits(v,True);z.retain_grad()
        kl=F.kl_div(z.log_softmax(-1),target,reduction='batchmean')
        trans=transition(z,target,keep) if args.method in ('cross','fixed') else z.new_zeros(())
        loss=.65*kl+.65*trans
        if args.smoke and trans.requires_grad:
            tg=torch.autograd.grad(trans,z,retain_graph=True)[0]
            assert tg.norm()>0 and torch.allclose(tg[::2],-tg[1::2])
            e.save('transition_grad.json',tg.tolist())
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True).item()
        opt.step()
        with torch.no_grad():
            with model.disable_adapter():assert torch.equal(teacher,logits(tv,True))
            delta=(z.detach()-logits(v,True)).norm().item()
        direct=[u.grad.norm().item() for u in (first,z)]
        assert min(direct+[g,delta])>0
        e.add('steps.jsonl',dict(i=i,block=block,keep=keep.tolist(),draft=draft.tolist(),gold=gold.tolist(),policy=policy.tolist(),teacher=teacher.tolist(),neutral=neutral.tolist() if args.smoke else None,target=target.tolist(),student=z.tolist(),first=first.tolist(),ce=ce.item(),kl=kl.item(),trans=trans.item(),delta=delta,grad=g,direct=direct,teacher_same=True,ps=ps,ts=ts))
        print(args.method,i,round(g,3),round(kl.item(),3),round(trans.item(),3),flush=True)
    model.eval(); model.save_pretrained(root/'adapter')
    norms=op.baseline.update_norms(model)
    assert any(v['frobenius'] for v in norms.values())
    with torch.no_grad():
        x=logits(v,True)
        model.load_adapter(root/'adapter',adapter_name='check')
        model.set_adapter('check');model.eval()
        assert torch.equal(x,logits(v,True))
    test('student');test('stems',True)
    e.save('receipt.json',dict(steps=(len(groups)+3)//4,norms=norms,reload=True,sha=data.digest(root/'adapter/adapter_model.safetensors')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--method',choices=['cross','plain','fixed','sft','independent','hard','smooth'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
