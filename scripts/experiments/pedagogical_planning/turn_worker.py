"""Separate multi-turn readout. No updates. Every one-token decision has its own chat prompt."""
from worker import OUT,load,sha,save,model_init,replay
import json,sys,traceback
def readout(net,prefix,options,letters):
    import torch
    ids=torch.tensor([prefix],device='cuda')
    raw=net(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=1).logits[0,-1].float()
    z=raw[options];i=int(z.argmax())
    return dict(ids=prefix,position=len(prefix)-1,options=options,logits=z.tolist(),arg=options[i],choice=letters[i],
           mass=float(raw.softmax(-1)[options].sum()),top=int(raw.argmax()),gap=float(z.topk(2).values.diff().neg()[0]))
def run(net,tok,task):
    import torch
    encode=lambda m:tok.apply_chat_template(m,tokenize=True,add_generation_prompt=True)
    assert task['ids']==encode(task['messages'])
    assert task['baseline_ids']==encode(task['baseline'])
    for letters,ids in zip(task['letters'],task['options'],strict=True):
        assert all(tok.encode(a,add_special_tokens=False)==[j] for a,j in zip(letters,ids,strict=True))
    base={'ids':task['baseline_ids'],'options':task['options']}
    reference=replay(net,tok,base,{'tokens':task['emitted']})
    m=task['messages'][:];parts=[]
    for i,(letters,opts) in enumerate(zip(task['letters'],task['options'],strict=True)):
        if i:m+=[{'role':'assistant','content':parts[-1]['choice']},{'role':'user','content':task['followup'][i-1]}]
        seq=encode(m)
        assert len(seq)<2048 and (i==0 or seq[:len(parts[-1]['ids'])+1]==parts[-1]['ids']+[parts[-1]['arg']])
        parts.append(readout(net,seq,opts,letters))
    tokens=[p['arg'] for p in parts]
    # Full transcript replay at causal positions. Future tokens must not affect these earlier logits.
    full=parts[-1]['ids']+tokens[-1:]
    ids=torch.tensor([full[:-1]],device='cuda')
    start=parts[0]['position']
    yy=net(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
           logits_to_keep=ids.shape[1]-start).logits[0].float()
    check=[yy[p['position']-start,p['options']].tolist() for p in parts]
    return dict(key=task['key'],ids=task['ids'],choice=''.join(p['choice'] for p in parts),tokens=tokens,
            trace=parts,reforced=check,baseline=reference)
def work():
    import torch
    spec=load('spec.json');assert spec['mode']=='turn'
    net,tok,audit=model_init(spec)
    tasks=[json.loads(s) for s in open('tasks.jsonl',encoding='utf8')]
    assert len(tasks)==spec['orders']==len(set(t['key'] for t in tasks))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),(OUT/'answers.jsonl').open('x',encoding='utf8') as f:
        for i,t in enumerate(tasks):
            print(json.dumps(run(net,tok,t),ensure_ascii=False,allow_nan=False),file=f,flush=True)
            if i%8==7 or i==len(tasks)-1:print('turn',i+1,'/',len(tasks),flush=True)
    save('done.json',dict(mode='turn',count=len(tasks),post=audit(),training=net.training,seed=spec['seed'],
        peak=torch.cuda.max_memory_allocated(),api=0,updates=0,output=sha(OUT/'answers.jsonl')))
if __name__=='__main__':
    assert __debug__
    OUT.mkdir()
    try:work()
    except Exception:
        (OUT/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise
