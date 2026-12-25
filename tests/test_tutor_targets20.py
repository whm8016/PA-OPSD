"""Preflight for online loss variants built on archived Qwen outputs."""
import ast, math
from pathlib import Path
import pytest,torch
from tokenizers import Tokenizer
from scripts.experiments.tutor_loss20 import P,SRC,sha,read,rows
from scripts.experiments.tutor_loss20.signals import signal,get_positions
from scripts.experiments.dk_teacher128 import qid
from scripts.experiments.first8_audit.run import TOKEN

def test_no_sampler_optimizer_drift():
    def find(key,fn):
        x=ast.parse((SRC/key).read_text('utf8'))
        return ast.dump(next(t for t in ast.walk(x) if isinstance(t,ast.FunctionDef) and t.name==fn))
    for fn in ("step","observe","ce"):
        assert find('learn.py',fn)==find('targeted.py',fn)
    assert sha(SRC/'learn.py')=="5362fb95d4ddbd0c6d1ac4636f9d5b5e0e823d74d3e55e8f320b85589349db1c"

@pytest.mark.parametrize("arm",["evidence","rotated","operator","entropy"])
@pytest.mark.parametrize("n",[1,3,8,19,108,192])
def test_scaled_first_gradient(arm,n):
    g=torch.Generator().manual_seed(n*3)
    s=torch.randn(n,51,generator=g,requires_grad=True)
    t=torch.randn(n,51,generator=g)
    t[0,3]=24.
    t.requires_grad_()
    pos=[] if arm=="entropy" else list(range(0,n,3))
    loss,grad,info=signal(s,t,arm,pos)
    (loss*.125).backward()
    assert t.grad is None
    assert (s.grad-grad*.125).abs().max()<1e-7
    teacher=t.detach().double().softmax(-1)
    student=s.detach().double().softmax(-1)
    if arm=="entropy":
        h=-(teacher*teacher.log()).sum(-1)
        v,idx=teacher.topk(16,dim=-1)
        w=v/v.sum(-1,keepdim=True)
        fwd=(w*(w.log()-student.gather(-1,idx).log())).sum(-1)
        r=(student*(student.log()-teacher.log())).sum(-1)
        assert info["marked"]==[i for i,j in enumerate(h) if j>.8] and 0 not in info["marked"]
        expected=(r+(h>.8)*fwd).mean().item()
    else:
        ix=sorted({(i+n//2)%n if arm=="rotated" else i for i in pos})
        assert ix==info["marked"]
        fk=(teacher*(teacher.log()-student.log())).sum(-1)
        expected=(fk.sum()+2*fk[ix].sum()).item()/(n+2*len(ix))
    assert math.isclose(expected,loss.item(),abs_tol=2e-6)

def test_real_ids():
    t=Tokenizer.from_file(str(TOKEN))
    q=rows(P/"fit.jsonl")
    s=rows(P.parent/"result/rollouts.jsonl")
    counts={"evidence":0,"operator":0}
    for x,v in zip(q,s,strict=True):
        assert x["id"]==v["id"]
        m=get_positions(lambda ids:t.decode(ids,skip_special_tokens=False),v["tokens"],qid(x))
        for key in counts:
            counts[key]+=bool(m[key])
            assert all(0<=i<len(v["tokens"]) for i in m[key])
        assert qid(x) not in m["cited"]
        assert "".join(m["cited"])=="".join(t.decode([v["tokens"][i]]) for i in m["evidence"])
    print(counts)
    assert min(counts.values())>40

def test_avoid_qid_formatting():
    txt="你看[123] 这题，[345] 之前做过。**先写** 5×2，再除以4"
    tokens=[ord(s) for s in txt]
    m=get_positions(lambda ids:"".join(map(chr,ids)),tokens,"123")
    assert m['cited']==['345'] and m['operators']==['×','除以']
    assert ''.join(txt[i] for i in m["evidence"])=='345'
