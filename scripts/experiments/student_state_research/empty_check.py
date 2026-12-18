"""Reproduce first-optimizer-step gradient expectations on a sparse annotated channel."""
from common import *
from sequence_data import th,prepare,Panel,ARMS
from net import Recall,F
def run(out):
    failed=RUN/'seq_42_02'
    assert read(failed/'status.json')['status']=='failed'
    sign(out,[failed/'failure.log',failed/'settings.json',source('features01')/'status.json',source('swap01')/'status.json',source('semantic01')/'status.json'])
    p=Panel()
    ids,batches,assets,sizes,width,other,sc=prepare(p,source('features01'),source('swap01'),source('semantic01'),2,MONTHS[0])
    seq=np.random.default_rng(42).permutation(len(batches['tr']))
    results=[]
    for kind in ('math','fusion'):
        th.manual_seed(42);model=Recall(kind,sizes,width)
        opt=th.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
        for step,j in enumerate(seq,1):
            z=batches['tr'][j];take=z['mask']
            n=int(assets[1][z['query']][take].any(-1).sum())
            opt.zero_grad(set_to_none=True)
            h=model.predict(z,*model(z,assets))
            loss=F.binary_cross_entropy_with_logits(h[take],z['grade'][take].float())
            loss.backward()
            th.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            grad=float(model.math.weight.grad.norm())
            w=model.math.weight.detach().clone()
            opt.step()
            delta=float((model.math.weight.detach()-w).norm())
            results.append(dict(kind=kind,step=step,batch=int(j),rows=int(take.sum()),coded=n,grad=grad,
                           delta=delta,weight_decay_only_error=float((model.math.weight.detach()-w*(1-.003*.01)).abs().max()),ids=z['idx'][take].numpy()))
            if n:break
    lines(out/'samples.jsonl',results)
    v=[{k:a for k,a in r.items() if k!='ids'} for r in results]
    save(out/'verified.json',v)
    print(v)
    for kind in ('math','fusion'):
        group=[r for r in v if r['kind']==kind]
        assert group[0]['coded']==0 and group[0]['grad']==0 and group[0]['weight_decay_only_error']<1e-7
        assert group[-1]['coded'] and group[-1]['grad']>0
