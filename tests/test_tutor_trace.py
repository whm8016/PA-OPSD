import torch
from scripts.experiments.tutor_drift.branch import candidate, fork, analyze
from scripts.experiments.tutor_drift.center import transform
from scripts.experiments.tutor_drift import trace
from safetensors.torch import load_file

def test_adjusted_scores():
    from transformers import RepetitionPenaltyLogitsProcessor
    from scripts.experiments.tutor_drift.penalty import penalize
    f=RepetitionPenaltyLogitsProcessor(1.05)
    ids=torch.tensor([[0,0,2,1],[2,1,4,4]])
    raw=torch.tensor([[3.0,2.,-1.,3.05,1.],[1.,0.,3.,0.,3.07]])
    v=torch.tensor([0,1,4])
    delta=torch.tensor([[.17,-4.,0.],[0.,1.,-.01]])
    seen=torch.zeros_like(raw,dtype=torch.bool).scatter_(1,ids,True)
    modified=raw.clone()
    modified[:,v]+=delta
    expect=f(ids,modified.clone())
    assert torch.equal(penalize(modified,seen),expect)
    left=expect.clone()
    left[:,v]=-torch.inf
    other,i=left.max(1)
    assert torch.equal(candidate(raw[:,v],other,i,v,delta,seen[:,v]),expect.argmax(1))

def test_cuda_tie_on_cpu():
    t=torch.tensor
    assert candidate(t([[27.125]]),t([25.833335876464844]),t([8997]),t([3837]),0.,t([[True]])).item()==3837

def test_vocab_tie_and_eos():
    v=torch.tensor([3,5])
    r=candidate(torch.tensor([[1.,1.],[3.,3.]]),torch.tensor([1.,3.]),torch.tensor([4,2]),v,0.)
    assert r.tolist()==[3,2]
    assert fork([1,2,151645],[1,2,151645]) is None
    assert fork([1,2,151645],[1,151645])==[1,151645]

def test_center_training_only():
    t={'h':torch.tensor([[2.,5.],[1.,2.],[2.,1.],[5.,1.],[4.,2.],[2.,4.]]),'lens':torch.ones(6,dtype=torch.long)}
    u={'h':torch.tensor([[100.,100.]])}
    a,b,m,r=transform(t,u,'center')
    assert torch.allclose(m,torch.tensor([3.5,3.]))
    assert torch.allclose(b['h'],(u['h']-m)*r)
    assert torch.allclose(a['h'].norm(),t['h'].norm())

def test_hook_does_not_change_generation(tmp_path,monkeypatch):
    torch.manual_seed(1216)
    class Model:
        def __init__(self):self.layer=torch.nn.Linear(16,30,bias=False)
        def get_output_embeddings(self):return self.layer
    lm=Model()
    p=torch.randn(4,8,16)
    ref=[dict(tokens=q) for q in lm.layer(p).argmax(-1).tolist()]
    def emit(model,tok,rows,out):
        z=torch.cat([model.layer(q) for q in p.split(1,1)],1)
        return [dict(tokens=q) for q in z.argmax(-1).tolist()]
    monkeypatch.setattr(trace,'emit',emit)
    v=torch.tensor([2,6,9,14])
    w=dict(vocab=v,A=torch.randn(16,3),B=torch.randn(3,4))
    trace.observe(lm,None,ref,ref,{'live':w},tmp_path)
    table=load_file(tmp_path/'batch000.safetensors')
    with torch.no_grad():
        y=lm.layer(p)
        y[...,v]+=((p/p.square().mean(-1,keepdim=True).sqrt())@w['A'])@w['B']
    assert torch.equal(table['live_top'],y.argmax(-1))
    b=torch.randn(4);perms=torch.stack([torch.randperm(4) for _ in range(9)])
    for j in range(4):
        full=analyze(ref[j]['tokens'],y[j].argmax(-1).tolist(),j,'live',table,w,(b,b,.5),perms)
        assert full['observed']==full['first']['complete']==full['first']['fp32']
