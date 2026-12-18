"""No parameter updates. Teacher logits, raw continuations and an isolated arithmetic fork."""
import engine as e
import torch,sys,math
from task import read,write,rows,add,digest,status,Path
def predict(batch,n=1):
    x,mask=e.pack(batch)
    assert (mask[:,-1]==1).all()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z=e.net(input_ids=x,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),
          logits_to_keep=n,use_cache=False).logits.float()
    assert z.shape[:2]==(len(batch),n) and torch.isfinite(z).all()
    return z
def summary(z,refs,base,observed):
    logp=z.log_softmax(-1);p=logp.exp()
    def entry(u):
        return dict(token=u,logit=float(z[u]),p=float(p[u]),logp=float(logp[u]),rank=int((z>z[u]).sum())+1)
    top=z.topk(6).indices.tolist()
    return dict(mode=top[0],best=e.tok.decode(top[:1]),top=[entry(k) for k in top],
            entropy=float(-(p*logp).sum()),to_plain=float((p*(logp-base.log_softmax(-1))).sum()),
            observed=entry(observed),choice={k:entry(v) for k,v in refs.items()})
def greedy(ps,prefixes):
    x,mask=e.pack(ps);seen=[]
    def capture(input_ids,scores):
        if not seen:seen.append(scores.detach().max(-1).indices.tolist())
        return scores
    with torch.autocast('cuda',dtype=torch.bfloat16):
        y=e.net.generate(x,attention_mask=mask,max_new_tokens=192-min(map(len,prefixes)),do_sample=False,
                   pad_token_id=e.tok.eos_token_id,use_cache=True,logits_processor=[capture])
    stops=e.net.generation_config.eos_token_id
    stops=set(stops) if isinstance(stops,(list,tuple)) else {stops or e.tok.eos_token_id}
    out=[]
    for j,(px,v) in enumerate(zip(prefixes,y[:,x.shape[1]:].tolist(),strict=True)):
        assert v[0]==seen[0][j]
        v=v[:192-len(px)];v=v[:next((k+1 for k,w in enumerate(v) if w in stops),len(v))]
        out.append(v)
    return out
def fork(o,groups,m,net):
    ex=read(e.D/'math.json')
    assert ex['i']==108 and e.tok.decode(ex['prefix'])==ex['text']
    plans=[groups[k][ex['row']]['prompt']+ex['prefix'] for k in m['modes']]
    root=predict(plans)[:,-1]
    before=None
    lp={}
    for key in ['correct','wrong']:
        seq=ex[key]
        logits=predict([p+seq[:-1] for p in plans],len(seq))
        vals=logits.log_softmax(-1)[:,range(len(seq)),seq]
        lp[key]=dict(values=vals.tolist(),diff=(logits[:,0]-root).abs().amax(-1).tolist())
        del logits
    ss=greedy(plans,[ex['prefix']]*len(plans))
    for j,k in enumerate(m['modes']):
        values={}
        for key,res in lp.items():
            v=res['values'][j]
            values[key]=dict(token_logp=v,total=sum(v),mean=sum(v)/len(v),shift_diff=res['diff'][j])
        add(o/'math.jsonl',dict(net=net,arm=k,**summary(root[j],m['subjects'],root[0],ex['wrong'][0]),**values,
            suffix=ss[j],text=e.tok.decode(ex['prefix']+ss[j],skip_special_tokens=True)))
@torch.no_grad()
def run():
    m=read(e.D/'manifest.json');o=e.O
    assert __debug__ and sys.argv[1]==m['stage'] and m['seed']==1216 and m['api']==m['steps']==0
    assert digest('plan.md')==m['plan'] and digest(__file__)==m['code']['worker.py']
    assert all(digest(e.D/f)==h for f,h in m['files'].items())
    paths={k:e.START if k=='parent' else Path('../../tutor_admit_20261217_r1/cycle03/result')/k for k in m['models']}
    for k,x in paths.items():assert digest(x/'adapter_model.safetensors')==m['sha'][k],str(x)
    e.load();e.restore(e.START)
    replay=rows(e.D/'replay.jsonl');assert len(replay)==12
    originals=e.infer(replay,'replay',192,12)
    assert all(x['expected']==y['tokens'] for x,y in zip(replay,originals,strict=True))
    print('REPLAY_OK',flush=True)
    groups={k:rows(e.D/(k+'.jsonl')) for k in m['modes']};people=rows(e.D/'anchors.jsonl')
    for xs in groups.values():
        for t,u,r in zip(xs,groups['plain'],people,strict=True):
            assert t['id']==r['id']==u['id'] and t['public'][1:]==u['public'][1:] and e.op.ids(e.tok,t['public'])==t['prompt']
            assert e.tok.decode(r['prefix'])==r['text']
    assert all(e.tok.encode(k,add_special_tokens=False)==[v] for k,v in m['subjects'].items())
    for net,path in paths.items():
        e.restore(path);assert not e.net.training and not torch.is_grad_enabled()
        fork(o,groups,m,net)
        for start in [0,12]:
            anchors=people[start:start+12];prefixes=[t['prefix'] for t in anchors]
            for k,xs in groups.items():
                ts=xs[start:start+12];ps=[t['prompt']+p for t,p in zip(ts,prefixes,strict=True)]
                z=predict(ps)[:,-1]
                if k=='plain':base=z.clone()
                for j,(t,r) in enumerate(zip(ts,anchors,strict=True)):
                    add(o/'fork.jsonl',dict(i=r['i'],net=net,arm=k,**summary(z[j],m['subjects'],base[j],r['observed'])))
                if k not in m['generate']:continue
                suffixes=greedy(ps,prefixes)
                for j,(t,p,s) in enumerate(zip(ts,prefixes,suffixes,strict=True)):
                    y=e.tok.decode(p+s,skip_special_tokens=True)
                    add(o/(net+'_'+k+'.jsonl'),dict(id=t['id'],prediction=t['prediction'],prompt=t['prompt'],
                         tokens=p+s,content=y,prefix=p,suffix=s,**status(t,y)))
                print('FINISHED',net,k,start+len(anchors),flush=True)
        e.audit(path,True)
        assert all(p.grad is None for p in e.net.parameters())
    write(o/'done.json',dict(hashes={f.name:digest(f) for f in o.glob('*.json*')},steps=0,api=0,seed=1216,
        entry=digest(__file__),models=m['sha'],batch=12,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':run()
