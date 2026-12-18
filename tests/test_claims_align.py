import torch
from scripts.experiments.tutor_claims.aligned import compare

def test_causal_alignment():
    xs=[dict(prompt=[8,9],prefix=[2],target=t) for t in [[3,4,5],[3,6]]]
    def read(group):
        app=[x['prompt']+x['prefix']+x['target'][:-1] for x in group]
        assert app==[[8,9,2,3,4],[8,9,2,3,6]]
        return torch.tensor(app)[:,-3:],torch.tensor([x['target'] for x in group])
    z,y=compare(xs,read,0)
    assert z.tolist()==[[2,3,4],[2,3,6]]
    assert y.tolist()==[[3,4,5],[3,6,-100]]
    for j,x in enumerate(xs):
        n=len(x['target'])
        assert z[j,:n].tolist()==[2]+x['target'][:-1]
        assert y[j,:n].tolist()==x['target']
