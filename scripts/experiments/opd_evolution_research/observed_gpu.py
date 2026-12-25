"""Reproduce the real frozen teacher path including tensor shape at the point of measurement."""
from pathlib import Path
import json,time
import torch
import gpu_shared as gs
import tutor_steps as ts
from gpu import save

def take(z,seq):
    a=torch.tensor(seq,device=z.device)
    y=z.log_softmax(-1).gather(1,a[:,None]).flatten()
    assert torch.isfinite(y).all() and torch.allclose(-y,torch.nn.functional.cross_entropy(z,a,reduction='none'))
    return y.tolist()

@torch.no_grad()
def run(out,base,adapter):
    net,tok,pin,cfg,static=gs.initialize(out,base,adapter,False)
    assert cfg['trainable']==pin['planned_updates']==0 and not net.training
    torch.use_deterministic_algorithms(True)
    cases=[json.loads(row) for row in Path('tasks.jsonl').read_text('utf8').splitlines()]
    assert len(cases)==pin['size']
    stamp=time.time();seen=0;calls=0
    for j,t in enumerate(cases):
        draft=t['words'];pfx=t['cuts']['at'];alts=t['answers']
        k=len(pfx);n=len(alts[0]);b=len(draft)
        assert len(alts[1])==n and draft[:k]==pfx and k<b<=224
        split=next(i for i,(u,v) in enumerate(zip(*alts)) if u!=v)
        for arm,c in t['prompts'].items():
            p=c['ids'];v={}
            assert p==tok.apply_chat_template(c['messages'],tokenize=True,add_generation_prompt=True)
            if arm in 'MN':
                actual=ts.full_logits(net,p,draft);calls+=1
                v['replay']=take(actual,draft)
                hit=(k+split<b and draft[k:k+split]==alts[0][:split])
                if hit:
                    q=actual[k+split];u=torch.tensor([a[split] for a in alts],device=q.device)
                    v['lp']=q.log_softmax(-1)[u].tolist()
                    v['prob']=q.softmax(-1)[u].tolist()
                if j==0:v['shift']=ts.probe_shift(net,p,draft)
                del actual
            for method in ('sentence','padded'):
                replies=[]
                for a in alts:
                    body=pfx+a+(draft[k+n:] if method=='padded' else [])
                    assert len(body)==(k+n if method=='sentence' else max(b,k+n))
                    z=ts.full_logits(net,p,body);calls+=1
                    replies.append(take(z[k:k+n],a))
                    del z
                assert replies[0][:split]==replies[1][:split]
                v[method]=replies
            gs.append(out/'positions.jsonl',dict(idx=t['idx'],q=t['q'],arm=arm,split=split,len=n,offset=len(p)-1+k,**v))
            seen+=1
        if j%4==0 or j+1==len(cases):print(j+1,len(cases),seen,calls,round(time.time()-stamp,1),flush=True)
    end=gs.check_model(net,pin['snapshot'],static,False)
    save(out/'done.json',dict(api=0,updates=0,teacher=end,unchanged=end==pin['snapshot'],n=seen,paths=calls,
                  seconds=time.time()-stamp,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':gs.execute(run)
