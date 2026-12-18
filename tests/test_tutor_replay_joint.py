"""Exercise the actual joint activation hook and causal loss on CPU, no weights downloaded."""
import torch
from types import SimpleNamespace
from scripts.experiments.tutor_replay.joint import table,residual
from scripts.experiments.tutor_replay.fit import fit,read,load_file
from scripts.experiments.study_cards.content_opsd import logits

class Causal(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(32,16)
        self.out=torch.nn.Linear(16,32,bias=False)
    def get_output_embeddings(self):
        return self.out
    def forward(self,input_ids,logits_to_keep,use_cache):
        h=self.emb(input_ids).cumsum(1)
        return SimpleNamespace(logits=self.out(h[:,-logits_to_keep:]))

def test_direct_update(tmp_path):
    torch.manual_seed(1216)
    model=Causal().eval().requires_grad_(False)
    xs=[dict(prompt=[7+i,4],prefix=[8],edits=[[7,5],[1,3,2],[9]],split='test') for i in range(4)]
    t=table(model,xs,torch.tensor([1,2,3,5,7,9]),tmp_path/'test.safetensors')
    assert not t['h'].is_inference()
    old=model.out.weight.clone()
    fit(t,t,tmp_path,'live',1216,True)
    a=load_file(tmp_path/'1216_live.safetensors')
    rec=read(tmp_path/'1216_live.json')
    handle=model.out.register_forward_hook(residual(a))
    for j,x in enumerate(xs):
        p=x['prompt']+x['prefix']
        for k,y in enumerate(x['edits']):
            z=logits(model,p,y)
            direct=model(torch.tensor([p+y]),len(p+y),False).logits[0,len(p)-1:-1]
            assert torch.allclose(z,direct,atol=1e-6)
            val=z.log_softmax(1)[torch.arange(len(y)),y].mean()
            assert abs(val.item()-rec['epochs'][0]['train']['mean'][j][k])<1e-5
    handle.remove()
    assert torch.equal(old,model.out.weight) and rec['distance']>0
