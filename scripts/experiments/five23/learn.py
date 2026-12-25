"""C and E differ only in live, prefix-matched Qwen-to-Qwen KL."""
import torch
from unittest.mock import patch
import original as ref
from torch.nn import functional as F


def matched_window(live,fix,k):
    # A greeting has no factual content. Without it the first action starts
    # at the first token. For later edits require the entire exact prefix.
    if k==3 and live[:k]!=fix[:k]:
        return 0,min(len(fix)-k,len(live))
    if len(live)<=k or live[:k]!=fix[:k]:
        return k,0
    return k,min(len(fix),len(live))-k


def loss_at(z,seq,k,teacher=None):
    z=z.float()
    if teacher is None:
        return F.cross_entropy(z[k:],torch.tensor(seq[k:],device=z.device))
    assert not teacher.requires_grad and teacher.shape==z.shape and k==0
    target=teacher.float().log_softmax(-1)
    return (target.exp()*(target-z.log_softmax(-1))).sum(-1).mean()


def branch(model,p,seq,k,coef,t=None):
    assert 0<=k<len(seq) and len(p)+len(seq)<=32768 and coef>0
    q=None
    if t is not None:
        assert k==0 and len(t)+len(seq)<=32768
        q=ref.tr.frozen(model,t,seq)
        assert not q.requires_grad
    model.train()
    z=ref.op.logits(model,p,seq)
    z.retain_grad()
    loss=loss_at(z,seq,k,q)
    (loss*coef).backward()
    with torch.no_grad():
        g=z.grad.float()
        norms=g.norm(dim=-1)
        assert torch.isfinite(g).all() and (norms[k:]>0).all() and (norms[:k]==0).all()
        diff=z.float().softmax(-1)
        if q is None:
            diff[torch.arange(len(seq),device=z.device),torch.tensor(seq,device=z.device)]-=1
            diff[:k]=0
        else:
            diff-=q.float().softmax(-1)
        diff*=coef/(len(seq)-k)
        error=float((diff-g).norm()/diff.norm())
        assert error<.012
        return dict(n=len(seq)-k,coef=coef,loss=float(loss),norms=norms.tolist(),error=error)


def grads(params):
    return [v.grad.detach().float().clone() for v in params]


def step(model,tok,batch,arm,opt,params,out,number):
    assert len(batch)==4 and opt.param_groups[0]['lr']==5e-5
    opt.zero_grad(set_to_none=True)
    old=[p.detach().clone() for p in params]
    ps=[ref.op.ids(tok,x['public']) for x in batch]
    active=[i for i,x in enumerate(batch) if x['active']]
    # Identical generation rule in both arms, no externally supplied prefix.
    live={}
    if active:
        limit=max(len(batch[i]['fix']) for i in active)
        seqs=ref.bridge.sample(model,tok,[ps[i] for i in active],limit,False)
        live=dict(zip(active,seqs,strict=True))
    with torch.no_grad():
        p,g=ps[0],batch[0]['demo'][:4]
        anchor=ref.tr.frozen(model,p,g).cpu()
        model.train()
        before=ref.op.logits(model,p,g).cpu()
    pending=[]
    logs=[]
    for i,(x,p) in enumerate(zip(batch,ps,strict=True)):
        demo=x['demo']
        r=dict(id=x['id'],i=x['i'],prompt=p,tokens=demo,active=x['active'])
        if x['active']:
            k=x['k']
            assert tok.decode(x['fix'][k:])==x['step'] and tok.decode(x['fix'][:3])=='小同学，'
            h,n=matched_window(live[i],x['fix'],k)
            r.update(k=k,h=h,live=live[i],available=n,live_text=tok.decode(live[i]))
            w=.375 if n and mode=='local' else .5
            r['demo']=branch(model,p,demo,0,w/4)
            r['fix']=branch(model,p,x['fix'],k,w/4)
            if n and mode=='local':
                t=ref.op.ids(tok,x['teacher'])
                assert t!=p
                r['teacher']=t
                pending.append((r,p,t,h,n))
        else:
            r['demo']=branch(model,p,demo,0,1./4)
        logs.append(r)
    ce=grads(params)
    # Mix 75% original C and 25% local KL only on triggered individuals.
    # Keep others at full CE.
    for r,p,t,k,n in pending:
        pre=r['live'][:k]
        suffix=r['live'][k:k+n]
        r['kl']=branch(model,p+pre,suffix,0,.25/4,t+pre)
    for r in logs:
        ref.append(out/'rollouts.jsonl',r)
    with torch.no_grad():
        both=grads(params)
        kd=[a-b for a,b in zip(both,ce)]
        def dot(x,y):
            return sum(float((u*v).sum()) for u,v in zip(x,y))
        nc=dot(ce,ce)**.5
        nk=dot(kd,kd)**.5
        assert nc>0 and ((nk>0)==bool(pending))
        cos=dot(ce,kd)/(nc*nk) if nk else None
        del kd,both,ce
    grad=float(torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True))
    assert grad>0 and all(v.grad is None for name,v in model.named_parameters() if '.default.' not in name)
    opt.step()
    with torch.no_grad():
        p,g=ps[0],batch[0]['demo'][:4]
        assert torch.equal(anchor,ref.tr.frozen(model,p,g).cpu())
        model.train()
        delta=float((before.float()-ref.op.logits(model,p,g).cpu().float()).norm())
        change=float(torch.stack([(a-b).float().square().sum() for a,b in zip(params,old)]).sum().sqrt())
        assert delta>0 and change>0 and all(int(opt.state[v]['step'])==number for v in params)
    ref.append(out/'steps.jsonl',dict(batch=number,grad=grad,base_equal=True,teacher_gradients=0,updated=True,student_change=change,logit_delta=delta,ce_norm=nc,kl_norm=nk,cosine=cos,active=len(active),matched=sum(z.get('available',0)>0 for z in logs),kl_rows=len(pending)))


def train(model,tok,rows,params,parent,out,arm,smoke):
    import json
    global mode
    mode=json.loads(open('bind.json',encoding='utf8').read())['key']
    assert mode in ('blend','local')
    torch.use_deterministic_algorithms(True)
    with patch.object(ref,'step',step):
        return ref.train(model,tok,rows,params,parent,out,arm,smoke)
