"""Cross-score actual student histories. No model update and no generation."""
import engine as e
from task import read,rows,write,add,digest
import sys,torch
@torch.no_grad()
def run():
    m=read(e.D/'manifest.json')
    assert m['stage']==sys.argv[1] and digest(__file__)==m['code']['worker.py'] and m['plan']==digest('plan.md')
    assert m['parent']==e.WEIGHT and m['lr']==m['api']==m['steps']==0
    assert all(digest(e.D/f)==h for f,h in m['files'].items())
    e.load();e.net.eval();torch.use_deterministic_algorithms(True)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for j,t in enumerate(rows(e.D/'train.jsonl')):
            assert all(t['encoded'][k]==e.op.ids(e.tok,y) for k,y in t['prompts'].items())
            for k,r in t['paths'].items():
                score(t,k,r)
            print(j,t['i'],flush=True)
    e.audit(e.START,True)
    assert all(p.grad is None for p in e.net.parameters()) and digest(e.START/e.W)==e.WEIGHT
    write(e.O/'done.json',dict(sha={f.name:digest(f) for f in e.O.glob('*.json*')},entry=digest(__file__),steps=0,api=0,peak=torch.cuda.max_memory_allocated()))
def score(t,k,r):
    lp={};p={}
    for key,prompt in t['encoded'].items():
        y=e.warm.reference(e.net,prompt,r)
        assert not y.requires_grad and len(y)==len(r) and e.net.active_adapter=='default'
        lp[key]=y.float().log_softmax(-1);p[key]=lp[key].exp()
    a,g,s,c=(p[name] for name in ('plain','generic','skill','copy'))
    result=dict(i=t['i'],id=t['id'],path=k,roll=r,top={},observed={},distance={},kl={},candidate={})
    for name,v in p.items():
        result['top'][name]=v.argmax(-1).tolist()
        result['observed'][name]=v[torch.arange(len(r)),r].tolist()
        result['kl'][name]=(v*(lp[name]-lp['plain'])).sum(-1).tolist()
    for name,vec in dict(increment=s-g,generic=g-a,skill=s-a,copy=c-a,corrected_g=g-c,corrected_s=s-c,shared=(s+g)*.5-a).items():
        result['distance'][name]=vec.square().sum(-1).tolist()
    for name,ids in t['advice'].items():
        n=next((j for j,(u,v) in enumerate(zip(r,ids)) if u!=v),min(len(ids),len(r)))
        if n<min(len(ids),len(r)):
            result['candidate'][name]=dict(j=n,token=ids[n],probs={h:float(v[n,ids[n]]) for h,v in p.items()})
    if t['step']==0 and k!='plain':
        prev=t['prior'][k]
        stats=dict(loss=float((p[k]*(lp[k]-lp['plain'])).sum(-1).mean()),match=int((a.argmax(-1)==p[k].argmax(-1)).sum()),grad=float((a-p[k]).norm()/(2*len(r))))
        result['old']=prev;result['replay']=stats
    add(e.O/'score.jsonl',result)
if __name__=='__main__':run()
