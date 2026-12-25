"""Controlled CE and EPI-OPSD steps. Uses main24's unweighted KL and live input hooks."""
from pathlib import Path
import copy,math
import torch


def target(x,branch):
    if branch=='first' and x['corr'] is not None:
        gold,mask=x['corr']['gold'],x['corr']['keep']
        assert gold[-1]!=151645 and x['kind']!='X'
    else:
        gold=x['full'];mask=[1]*len(gold)
        assert gold[-1]==151645
    assert 0<sum(mask)<=len(gold) and mask==[0]*(len(gold)-sum(mask))+[1]*sum(mask)
    return gold,mask

def ce_value(logits,labels,mask):
    per=torch.nn.functional.cross_entropy(logits.float(),labels,reduction='none')
    weights=torch.as_tensor(mask,dtype=torch.float32,device=logits.device)
    return (per*weights).sum()/weights.sum()

@torch.no_grad()
def check_ce(z,labels,mask,batch,weight):
    assert batch==4 and weight in (1.,.5)
    obs=z.grad.float()
    assert torch.isfinite(obs).all() and not obs[:len(mask)-sum(mask)].count_nonzero()
    totals=[];diff=[]
    for j in range(0,len(mask),24):
        k=min(j+24,len(mask))
        p=z[j:k].float().softmax(-1)
        p[torch.arange(k-j,device=z.device),labels[j:k]]-=1
        g=p*(weight/batch/sum(mask))*torch.tensor(mask[j:k],device=z.device)[:,None]
        diff.append((obs[j:k]-g).norm());totals.append(g.norm())
    err=(torch.stack(diff).norm()/torch.stack(totals).norm().clamp_min(1e-14)).item()
    assert err<.012 and obs.norm()>0
    return err,obs.norm(dim=-1).tolist()

def step(model,tok,batch,spec,opt,params,out,n):
    from prior import forward_kl, traced, check_logits_grad
    from scripts.experiments.study_cards.plan_a import train as tr
    from scripts.experiments.study_cards.plan_a.train import append,bridge,op
    from deterministic import fingerprint
    branch,online,feedback=spec
    assert (not feedback or online) and len(batch)==4
    opt.zero_grad(set_to_none=True)
    ps=[op.ids(tok,x['public']) for x in batch]
    assert max(map(len,ps))+320<=32768
    ss=bridge.sample(model,tok,ps,192,False) if online else [None]*4
    for i,(x,p,s) in enumerate(zip(batch,ps,ss,strict=True)):
        gold,keep=target(x,branch)
        wc=.5 if online else 1.
        model.train()
        z=traced(op.logits,model,p,gold,'default')
        z.retain_grad()
        labels=torch.as_tensor(gold,device=z.device)
        ce=ce_value(z,labels,keep)
        (wc*ce/len(batch)).backward()
        err,cg=check_ce(z,labels,keep,len(batch),wc)
        record=dict(i=x['i'],id=x['id'],kind=x['kind'],prompt=p,gold=gold,keep=keep,ce=ce.item(),
            ce_error=err,ce_gradient=cg,ce_weight=wc,kl_weight=1.-wc,extra=False,tokens=s,teacher=None,
            kl=None,kl_range=None,response=None,kl_gradient=[],kl_error=None,loss=wc*ce.item(),
            input_shift_verified=True,student_offset=len(p)-1,teacher_offset=None)
        if not online and i==0:
            anchor=(p,gold,z.detach().cpu(),None,None)
        del z,labels,ce
        if online:
            extra=x['extra'] if feedback else ''
            assert bool(extra)==(feedback and x['kind']!='X')
            msg=copy.deepcopy(x['teacher'])
            msg[-1]['content']+=extra
            t=op.ids(tok,msg)
            assert t!=p and len(t)+len(s)<=32768 and 0<len(s)<=192
            ref=traced(tr.frozen,model,t,s,'snapshot')
            assert not ref.requires_grad and model.active_adapter=='default'
            model.train()
            y=traced(op.logits,model,p,s,'default')
            assert y.requires_grad and ref.shape==y.shape
            y.retain_grad()
            kl=forward_kl(y,ref)
            (kl*(.5/len(batch))).backward()
            kg=y.grad.float().norm(dim=-1).tolist()
            ke=check_logits_grad(y,len(batch),0,len(s),teacher=ref,weight=.5)
            assert max(kg)>0 and kl.item()>-1e-5
            if i==0:anchor=(p,s,y.detach().cpu(),t,ref.detach().cpu())
            record.update(extra=bool(extra),teacher=t,kl=kl.item(),kl_range=[0,len(s)],kl_gradient=kg,
                kl_error=ke,teacher_offset=len(t)-1,response=tok.decode(s,skip_special_tokens=True),
                loss=record['loss']+.5*kl.item())
            del ref,y,kl
        append(out/'rollouts.jsonl',record)

    p,s,student,t,teacher=anchor
    assert all(p.grad is not None for p in params)
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True).item()
    assert norm>0 and opt.param_groups[0]['lr']==5e-5
    opt.step()
    assert all(opt.state[p]['step'].item()==n for p in params)
    fp=fingerprint(params) if n==1 else None
    with torch.no_grad():
        if online:assert torch.equal(teacher,tr.frozen(model,t,s).cpu())
        model.train()
        delta=(student.float()-op.logits(model,p,s).cpu().float()).norm().item()
        assert 0<delta<float('inf')
    append(out/'steps.jsonl',dict(batch=n,grad=norm,examples=len(batch),updated=True,seed=42+(n-1)*4,lr=5e-5,
        logit_delta=delta,teacher_logits_equal=True if online else None,first_fingerprint=fp))

def run(net,tok,rows,params,parent,out,cfg):
    from scripts.experiments.study_cards.plan_a import warm
    from scripts.experiments.study_cards.plan_a.train import append,op
    from deterministic import fingerprint
    spec=cfg['spec']
    assert spec[0] in ['full','first'] and len(rows)==(4 if cfg['short'] else 128)
    opt=torch.optim.AdamW(params,lr=5e-5,weight_decay=0.)
    for i in range(0,len(rows),4):
        torch.manual_seed(42+i)
        step(net,tok,rows[i:i+4],spec,opt,params,out,i//4+1)
        print(cfg['arm'],i+4,i//4+1,flush=True)
    norms=warm.audit(net,parent,initial=False)
    net.eval()
    net.save_pretrained(out/'adapter',selected_adapters=['default'])
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    path=out/'adapter/adapter_model.safetensors'
    with torch.no_grad():
        p=op.ids(tok,rows[0]['public']);s=rows[0]['full']
        before=op.logits(net,p,s)
        fp=fingerprint(params)
        saved=load_file(str(path))
        assert len(saved)==392
        # An actual reload, guard against a silent no-op with one erased matrix.
        params[-1].zero_()
        assert fingerprint(params)!=fp
        set_peft_model_state_dict(net,saved,adapter_name='default')
        assert fingerprint(params)==fp and torch.equal(before,op.logits(net,p,s))
        append(out/'reload.jsonl',dict(fingerprint=fp,erased_and_restored=True,logits_equal=True))
    return len(rows)//4,norms
