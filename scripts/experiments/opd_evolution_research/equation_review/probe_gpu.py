"""Identical draft tokens, including failed drafts. Teacher-only context is entirely pre-draft."""
import json, math, sys, time, traceback, pathlib, hashlib
from pathlib import Path
import torch
from gpu import load,read,save,digest
import policy_gpu as pg

def decode(tok,ids):
    return tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
def render_check(tok,t):
    assert tok.apply_chat_template(t['msg'],tokenize=True,add_generation_prompt=True)==t['head']['P']
    assert all(tok.apply_chat_template([t['msg'][0],dict(role='user',content=t['msg'][1]['content']+s)],
               tokenize=True,add_generation_prompt=True)==t['head'][k] for k,s in t['private'].items())
    scaffold=tok.apply_chat_template(t['msg']+[dict(role='assistant',content='ok'),dict(role='user',content=t['review'])],
                           tokenize=True,add_generation_prompt=True)
    assert scaffold==t['head']['P']+tok.encode('ok',add_special_tokens=False)+[151645]+t['suffix']
def review(t,draft,view='P'):
    return t['head'][view]+draft+([] if draft[-1]==151645 else [151645])+t['suffix']

@torch.no_grad()
def draft(model,tok,prompts,random=False,limit=36):
    model.eval()
    ids,mask,_=pg.tensors(prompts,tok.pad_token_id)
    sampling=dict(temperature=.9,top_p=.95,top_k=0) if random else dict(temperature=None,top_p=None,top_k=None)
    o=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=limit,use_cache=True,
           do_sample=random,pad_token_id=tok.pad_token_id,eos_token_id=151645,
           repetition_penalty=1.,**sampling)
    seq=o[:,ids.shape[1]:].tolist()
    for i,s in enumerate(seq):
        if 151645 in s:
            n=s.index(151645)+1
            assert all(x==tok.pad_token_id for x in s[n:])
            seq[i]=s[:n]
    return seq

def pack(prompts,targets,pad):
    lengths=[len(a)+len(b)-1 for a,b in zip(prompts,targets,strict=True)]
    width=max(lengths); end=max(map(len,targets))
    assert width<960 and min(map(len,targets))>0 and min(map(len,prompts))>0
    ids,mask,pos=pg.tensors([a+b[:-1] for a,b in zip(prompts,targets,strict=True)],pad)
    take=torch.tensor([[0]*(end-len(t))+t for t in targets],device='cuda')
    ok=torch.tensor([[False]*(end-len(t))+[True]*len(t) for t in targets],device='cuda')
    # Left padding. Row width-len(target) is the final prompt token in every example.
    assert all(int(ids[i,width-len(t)])==prompts[i][-1] for i,t in enumerate(targets))
    return dict(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=end),take,ok

def forward(model,tok,prompts,targets):
    kw,idx,mask=pack(prompts,targets,tok.pad_token_id)
    logits=model(**kw).logits.float()
    assert logits.shape[:2]==idx.shape
    return logits,idx,mask

@torch.no_grad()
def measure(model,tok,prompts,targets):
    logits,t,mask=forward(model,tok,prompts,targets)
    gold=logits.log_softmax(-1).gather(2,t.unsqueeze(-1)).squeeze(-1)
    return [dict(logps=a[m].tolist(),top=b[m].tolist(),n=int(m.sum())) for a,b,m in zip(gold,logits.argmax(-1),mask)]

@torch.no_grad()
def shifts(model,tok,p,t):
    # No padding, fresh full prefixes. Audit first, middle and final targets.
    a=measure(model,tok,[p],[t])[0]; diffs=[]
    for j in sorted({0,len(t)//2,len(t)-1}):
        x=torch.tensor([p+t[:j]],device='cuda')
        z=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,logits_to_keep=1).logits[0,-1].float()
        value=float(z.log_softmax(-1)[t[j]])
        diffs.append(dict(j=j,seq=len(p)+j-1,first=len(p)-1,logp=value,
            joined=a['logps'][j],error=abs(value-a['logps'][j]),token=t[j]))
    return diffs

def serve(out,model,tok,spec):
    tasks=[json.loads(x) for x in read('tasks.jsonl').splitlines()]
    assert spec['n']==len(tasks)
    for t in tasks:render_check(tok,t)
    base=[(k,p._version,p.data_ptr()) for k,p in model.named_parameters()]
    batch=spec['batch']; start=time.monotonic(); checks=[]
    for i in range(0,len(tasks),batch):
        group=tasks[i:i+batch]
        for stochastic in (False,True):
            seed=spec['seed']+i+int(stochastic)
            torch.manual_seed(seed)
            prompts=[t['head']['P'] for t in group]
            raw=draft(model,tok,prompts,stochastic)
            full=[dict(i=t['i'],q=t['q'],random=stochastic,seed=seed,batch=len(group),
                 draft=d,raw=decode(tok,d),views={}) for d,t in zip(raw,group)]
            # Equal number of examples, position, order and decoding for each view.
            for view in spec['views']:
                heads=[review(t,d,view) for t,d in zip(group,raw)]
                refs=[t['gold'] for t in group]
                ratings=measure(model,tok,heads,refs)
                generated=draft(model,tok,heads)
                for row,p,t,score,new in zip(full,heads,group,ratings,generated):
                    assert len(t['gold'])==score['n']
                    row['views'][view]=dict(head=p,tokens=new,text=decode(tok,new),**score)
                if i==0 and not stochastic and view in ('P','M'):
                    checks.append(dict(view=view,i=group[0]['i'],audit=shifts(model,tok,heads[0],refs[0])))
            for row in full:pg.append(out/'samples.jsonl',row)
        print('paired',i+len(group),'of',len(tasks),'seconds',round(time.monotonic()-start,1),flush=True)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert base==[(k,p._version,p.data_ptr()) for k,p in model.named_parameters()]
    save(out/'done.json',dict(n=len(tasks),samples=2*len(tasks),base=spec['base'],unchanged=True,
        checks=checks,api=0,updates=0,peak=torch.cuda.max_memory_allocated()))

def main():
    out=Path('result');out.mkdir()
    save(out/'status.json',dict(status='running'))
    try:
        model,tok,spec=pg.initialize(out,Path(sys.argv[1]))
        serve(out,model,tok,spec)
        save(out/'status.json',dict(status='done'))
    except BaseException:
        save(out/'status.json',dict(status='failed',error=traceback.format_exc()))
        raise

if __name__=='__main__':main()
