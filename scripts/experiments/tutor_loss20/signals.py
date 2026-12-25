"""Loss variants evaluated on actual student tokens. Helpers are also used for CPU verification."""
import re
import math
import json
import torch

IDS = re.compile(r"\[([0-9]{1,8})\]")
OPERATORS = re.compile(r"(?<![-*])[+＋−\-×÷=＝*/](?![-*])|加上|减去|乘以|除以")
ENTROPY_GATE = 0.8
TOP = 16

def get_positions(decode, tokens, qid):
    # 'decode(tokens)' is authoritative. Re-tokenizing sampled text could move a digit.
    text = decode(tokens)
    ends = [0]
    for i in range(1, len(tokens)):
        chunk = decode(tokens[:i]).rstrip("\ufffd")
        assert text.startswith(chunk)
        ends.append(len(chunk))
    ends.append(len(text))
    assert ends == sorted(ends)
    examples = [m for m in IDS.finditer(text) if m[1] != qid]
    history = [m.span(1) for m in examples]
    mathmarks = [m.span(0) for m in OPERATORS.finditer(text)]
    def positions(spans):
        return [i for i,(u,v) in enumerate(zip(ends,ends[1:])) if u<v and any(u<b and v>a for a,b in spans)]
    return {"evidence":positions(history),"operator":positions(mathmarks),
            "cited":[m[1] for m in examples],"operators":[text[i:j] for i,j in mathmarks]}

def signal(s, t, mode, indices):
    """Return selected scalar, exact per-logit gradient, and detached auxiliary trace."""
    assert s.ndim==2 and t.shape==s.shape and len(s)>0
    ls=s.float().log_softmax(-1)
    lt=t.detach().float().log_softmax(-1)
    ps,pt=ls.detach().exp(),lt.exp()
    if mode=="entropy":
        assert not indices
        # Transfer of EOPD eqs. 9-10. Dense exact reverse KL replaces its PPO estimate.
        h=-(pt*lt).sum(-1)
        active=h>ENTROPY_GATE
        v,j=lt.topk(TOP,dim=-1)
        sub=v.log_softmax(-1)
        fkl=(sub.exp()*(sub-ls.gather(-1,j))).sum(-1)
        rkl=(ls.exp()*(ls-lt)).sum(-1)
        loss=(rkl+active*fkl).mean()
        with torch.no_grad():
            z=ls.detach()-lt
            grad=ps*(z-(ps*z).sum(-1,keepdim=True))
            grad+=(ps-torch.zeros_like(ps).scatter(-1,j,sub.exp()))*active[:,None]
            grad/=len(s)
        note=dict(marked=active.nonzero().flatten().tolist(),entropy=h.tolist(),coverage=v.exp().sum(-1).tolist(),
                  reverse=rkl.detach().mean().item(),add_fkl=(active*fkl.detach()).mean().item())
    else:
        assert mode in ("evidence","operator","rotated")
        w=torch.ones(len(s),device=s.device)
        if indices:w[indices]=3
        # Isolate localization against the same number of boosted positions, half a reply away.
        if mode=="rotated":w=w.roll(len(s)//2)
        loss=((pt*(lt-ls)).sum(-1)*w).sum()/w.sum()
        grad=(ps-pt)*(w/w.sum())[:,None]
        note=dict(marked=(w>1).nonzero().flatten().tolist(),weight_sum=int(w.sum().item()))
    assert not grad.requires_grad and math.isfinite(float(loss.detach()))
    return loss,grad,note

class Collector:
    def __init__(self,tok,rows,mode,out,ref):
        self.tok,self.rows,self.mode,self.out,self.ref=tok,rows,mode,out,ref
        self.old_sample=ref.bridge.sample
        self.pending=[]
        self.n=0
    def sample(self,model,tok,ps,cap,fixed):
        assert cap==192 and not fixed and not self.pending
        batch=self.rows[self.n:self.n+len(ps)]
        assert [self.ref.op.ids(tok,x["public"]) for x in batch]==ps
        samples=self.old_sample(model,tok,ps,cap,fixed)
        self.pending.extend(zip(batch,samples,strict=True))
        return samples
    def objective(self,y,t,stats):
        row,tokens=self.pending.pop(0)
        assert len(tokens)==len(y)
        qid=row["public"][1]["content"].splitlines()[1].strip("[]")
        marks=get_positions(self.tok.decode,tokens,qid)
        mask=marks["evidence"] if self.mode in ("evidence","rotated") else marks["operator"] if self.mode=="operator" else []
        loss,grad,note=signal(y,t,self.mode,mask)
        # For unchanged teacher/student and prefix, check relative logit errors after BF16 rounding.
        target=grad*.125
        first=self.n<4
        rec=dict(id=row["id"],method=self.mode,tokens=tokens,qid=qid,marks=marks,**note)
        self.n+=1
        def compare(g):
            norm=target.norm().item()
            rel=(g.float()-target).norm().item()/max(1e-24,norm)
            assert rel<.012,rel
            if first:stats["checks"].append(rel)
            rec["rel"]=rel
            self.ref.append(self.out/"decision.jsonl",rec)
        y.register_hook(compare)
        return loss
