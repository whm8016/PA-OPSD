"""Teacher-side single next-token intervention, with per-example log of observed prefixes."""
import torch,sys
from transformers import LogitsProcessor
import engine as e
from task import Path,read,rows,digest,write,add,status,facts
from boundary import eligible

class Event(LogitsProcessor):
    def __init__(self,batch,width,action):
        self.width=width;self.action=action
        self.ends=[facts(t)[1:] for t in batch];self.events=[None]*len(batch)
    def __call__(self,input_ids,scores):
        n=input_ids.shape[1]-self.width
        if not 1<=n<=35:return scores
        for j,sequence in enumerate(input_ids[:,self.width:].tolist()):
            if self.events[j] is not None:continue
            text=e.tok.decode(sequence,skip_special_tokens=False)
            if not eligible(text,*self.ends[j]):continue
            values=scores[j].float();assert torch.isfinite(values[self.action])
            best=int(values.argmax())
            self.events[j]=dict(prefix=sequence,index=n,natural=best,token=self.action,changed=best!=self.action,
               probability=float(values.softmax(0)[self.action]),gap=float(values[best]-values[self.action]))
            scores[j].fill_(float('-inf'));scores[j,self.action]=0.
        return scores

@torch.no_grad()
def run():
    m=read(e.D/'manifest.json')
    assert m['stage']==sys.argv[1] and m['parent']==e.WEIGHT and m['seed']==1216
    assert m['steps']==m['api']==m['lr']==0 and m['limit']==192 and m['batch']==12
    assert m['plan']==digest('plan.md') and all(digest(e.D/f)==h for f,h in m['files'].items())
    assert all(digest(f)==h for f,h in m['code'].items() if f!='prepare.py')
    e.load()
    assert not e.net.training and not torch.is_grad_enabled()
    replay=rows(e.D/'replay.jsonl')
    old=e.infer(replay,'replay',192,12)
    assert [t['expected'] for t in replay]==[x['tokens'] for x in old]
    print('REPLAY_OK',len(old),flush=True)
    ts=rows(e.D/'pool.jsonl');assert len(ts)==31
    assert all(t['prompt']==e.op.ids(e.tok,t['public']) for t in ts)
    plain=e.infer(ts,'plain',192,12)
    stops=e.net.generation_config.eos_token_id
    stops={stops} if isinstance(stops,int) else set(stops or [e.tok.eos_token_id])
    for name,action in m['policy'].items():
        if action is None:continue
        for start in range(0,len(ts),12):
            group=ts[start:start+12];x,mask=e.pack([t['prompt'] for t in group])
            proc=Event(group,x.shape[1],action)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=e.net.generate(x,attention_mask=mask,max_new_tokens=192,do_sample=False,pad_token_id=e.tok.eos_token_id,
                    use_cache=True,logits_processor=[proc])
            for t,ids,info,ref in zip(group,out[:,x.shape[1]:].tolist(),proc.events,plain[start:start+12],strict=True):
                ids=ids[:next((j+1 for j,w in enumerate(ids) if w in stops),len(ids))]
                if info:
                    n=info['index']
                    assert info['prefix']==ids[:n]==ref['tokens'][:n] and ids[n]==action and ref['tokens'][n]==info['natural']
                if not info or not info['changed']:assert ids==ref['tokens']
                text=e.tok.decode(ids,skip_special_tokens=True)
                add(e.O/(name+'.jsonl'),dict(id=t['id'],prediction=t['prediction'],prompt=t['prompt'],tokens=ids,content=text,event=info,**status(t,text)))
            print(name,start+len(group),flush=True)
    e.audit(e.START,True)
    assert digest(e.START/e.W)==m['parent'] and all(t.grad is None for t in e.net.parameters())
    write(e.O/'done.json',dict(sha={p.name:digest(p) for p in e.O.glob('*.json*')},entry=digest(__file__),
        peak=torch.cuda.max_memory_allocated(),steps=0,api=0,batches=[12,12,7],penalty=e.net.generation_config.repetition_penalty,version=m['parent']))
if __name__=='__main__':run()
