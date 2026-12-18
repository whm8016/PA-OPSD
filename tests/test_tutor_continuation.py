from pathlib import Path
import torch
from scripts.experiments.tutor_inheritance.loss import objective,MODES
from scripts.experiments.tutor_continuation.score import pair
from scripts.experiments.tutor_continuation.plan import read,rows
def test_all_modes():
    torch.manual_seed(1216)
    labels=torch.tensor([[-100,-100,7,3],[1,4,5,1]])
    signal=torch.tensor([[0.,0.,3.,4.],[2.,2.,1.,3.]],requires_grad=True)
    z=torch.randn(2,4,17,requires_grad=True)
    for mode in MODES:
        z.grad=None
        loss,w,nll=objective(z,labels,signal,mode)
        loss.backward()
        assert not w.requires_grad and signal.grad is None
        assert torch.allclose(w.sum(1),torch.ones(2)) and not w[labels==-100].count_nonzero()
        with torch.no_grad():
            g=z.softmax(-1)
            i,j=torch.where(labels!=-100)
            g[i,j,labels[i,j]]-=1
            assert torch.allclose(z.grad,g*w[:,:,None]/2,atol=1e-7)
def test_paired():
    a={i:dict(key=str(i),q=str(i//2),joint=False) for i in range(4)}
    assert pair(a,a)['p']==1
    c={i:dict(r,joint=True) for i,r in a.items()}
    assert pair(a,c)['p']==.5
    assert pair(c,a)['down']==[0,1,2,3]
def test_inputs():
    b=Path('outputs/pa_opsd/tutor_continuation_20261216_r1')
    tr=rows(b/'screen01/feedback.jsonl')
    conf=rows(b/'screen01/confirm.jsonl')
    assert len(tr)==34 and len(conf)==18
    assert not {t['id'].split('||')[0] for t in tr}&{t['id'].split('||')[0] for t in conf}
    stage=b/'cycle01_in'
    seq=read(stage/'live.json')
    assert sum(len(t['tail']) for t in seq)==276 and len({r['q'] for r in seq})==6
    assert all(t['i'] in {v['i'] for v in tr} for t in seq)
