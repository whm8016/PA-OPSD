"""Offline BUPT worker. Pin exact joint-42 adapter. No labels, training, judge or network."""
from pathlib import Path
import json,sys,hashlib,tarfile,traceback
OUT=Path('result')
def load(p):return json.loads(Path(p).read_text('utf8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,v):
    with (OUT/name).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def tensors(ps,pad):
    import torch
    n=max(map(len,ps))
    assert n<32768 and all(ps)
    ids=torch.tensor([[pad]*(n-len(x))+x for x in ps],device='cuda')
    mask=torch.tensor([[0]*(n-len(x))+[1]*len(x) for x in ps],device='cuda')
    return ids,mask,(mask.cumsum(-1)-1).masked_fill(mask==0,0)
def model_init(spec):
    assert spec['api']==spec['updates']==0 and not spec['training']
    assert all(sha(f)==h for f,h in spec['files'].items())
    with tarfile.open('old.tgz') as archive:
        for m in archive.getmembers():
            if not (m.name.endswith('.py') or m.name=='pin/base_verification.json'):continue
            p=Path(m.name);assert not p.is_absolute() and '..' not in p.parts and m.isfile()
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as out:out.write(archive.extractfile(m).read())
    assert load('pin/base_verification.json')['verified']==spec['base']
    from scripts.experiments.study_cards.plan_a.train import op
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from transformers import AutoTokenizer
    import torch,peft,transformers
    from safetensors.torch import load_file
    base=Path(sys.argv[1])
    revision=op.verified_base(Path('pin'),base)['base_revision']
    assert revision=='a09a35458c702b33eeacc393d103063234e8bc28'
    home=Path.home()/'opsd-bupt/runs/grounded_opd_bupt_20261215_r1/uniform/adapter'
    file=home/'adapter_model.safetensors'
    assert sha(file)==spec['adapter'] and sha(home/'adapter_config.json')==spec['cfg']
    torch.manual_seed(spec['seed'])
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    net=op.baseline.new_student(base)
    reduce_mlp_peak(net,training_only=True)
    net.load_adapter(str(home),adapter_name='test')
    net.set_adapter('test')
    net.requires_grad_(False);net.eval()
    def audit():
        weights=load_file(str(file));n=len(weights)
        assert not net.training and net.active_adapter=='test'
        for k,t in net.named_parameters():
            assert not t.requires_grad and t.grad is None
            if '.test.' in k:assert torch.equal(t.cpu(),weights.pop(k.replace('.test.','.')))
        assert n==392 and not weights
        return n
    save('config.json',dict(spec=sha('spec.json'),revision=revision,adapter=sha(file),loaded=audit(),gpu=torch.cuda.get_device_name(),
         torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,training=False,api=0,updates=0))
    return net,tok,audit
def plan(net,tok,group):
    import torch
    prompts=[x['ids'] for x in group]
    ids,mask,pos=tensors(prompts,tok.pad_token_id)
    history=None;details=[[] for _ in group];lengths=[len(p) for p in prompts]
    sample=[[] for _ in group]
    for f in range(5):
        z=net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=True,past_key_values=history,logits_to_keep=1)
        history=z.past_key_values
        all_logits=z.logits[:,-1,:].float()
        opts=[x['options'][f] for x in group]
        legal=torch.tensor(opts,device='cuda')
        partial=all_logits.gather(1,legal)
        idx=partial.argmax(1,keepdim=True)
        action=legal.gather(1,idx)
        best=all_logits.argmax(1)
        mass=all_logits.softmax(1).gather(1,legal).sum(1)
        for j,row in enumerate(group):
            pick=action[j,0].item();sample[j].append(pick)
            details[j].append(dict(position=lengths[j]+f-1,options=opts[j],logits=partial[j].tolist(),
                mass=mass[j].item(),top=best[j].item(),arg=pick))
        ids=action
        mask=torch.cat((mask,torch.ones_like(ids)),dim=1)
        pos=pos[:,-1:]+1
    return [dict(choice=tok.decode(a),tokens=a,trace=d) for a,d in zip(sample,details,strict=True)]
def replay(net,tok,row,ans):
    import torch
    # Teacher forcing, no cache; logit at j-1 predicts the j-th emitted constrained action.
    ids=torch.tensor([row['ids']+ans['tokens'][:-1]],device='cuda')
    z=net(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=5).logits[0].float()
    return [v[opts].tolist() for v,opts in zip(z,row['options'],strict=True)]
def speak(net,tok,group):
    import torch
    prompts=[x['ids'] for x in group];limit=96
    ids,mask,_=tensors(prompts,tok.pad_token_id)
    eos=net.generation_config.eos_token_id
    stops=set(eos if type(eos)==list else [eos or tok.eos_token_id])
    output=net.generate(ids,attention_mask=mask,max_new_tokens=limit,use_cache=True,do_sample=False,pad_token_id=tok.pad_token_id)
    n=ids.shape[1];assert torch.equal(output[:,:n],ids)
    results=[]
    for suffix in output[:,n:].tolist():
        j=next((i+1 for i,x in enumerate(suffix) if x in stops),len(suffix))
        tokens=suffix[:j]
        results.append(dict(tokens=tokens,text=tok.decode(tokens,skip_special_tokens=True),end=tokens[-1] in stops))
    return results
def grade(net,tok,group):
    # Candidate order is arbitrary. Score full suffix from first token through EOS.
    import torch
    res=[]
    for row in group:
        pre=row['ids'];alts=row['alternatives'];n=len(alts[0])
        assert len(alts)==2 and n==len(alts[1]) and n>2
        ids=torch.tensor([pre+a[:-1] for a in alts],device='cuda')
        z=net(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,logits_to_keep=n).logits.float()
        assert z.shape[:2]==(2,n)
        targets=torch.tensor(alts,device='cuda')[:,:,None]
        logs=z.log_softmax(-1).gather(2,targets)[:,:,0]
        k=next(i for i,(a,b) in enumerate(zip(*alts)) if a!=b)
        assert torch.allclose(z[0,:k+1,:],z[1,:k+1,:],atol=.01,rtol=.001)
        res.append(dict(tokens=alts,logp=logs.tolist(),first=k,start_logit=len(pre)-1,last_logit=ids.shape[1]-1,
                     first_logits=z[0,k,[a[k] for a in alts]].tolist()))
    return res
def work():
    import torch
    cfg=load('spec.json')
    net,tok,audit=model_init(cfg)
    tasks=[json.loads(s) for s in Path('tasks.jsonl').read_text('utf8').splitlines()]
    assert len(tasks)==cfg['orders']==len({v['key'] for v in tasks})
    mode=cfg['mode']
    for x in tasks:
        ids=tok.apply_chat_template(x['messages'],tokenize=True,add_generation_prompt=True)
        if mode=='math':ids+=x['plan_tokens']+tok.encode(x['tail'],add_special_tokens=False)
        assert x['ids']==ids and len(ids)+max(96,max(map(len,x.get('alternatives',[[0]]))))<cfg['limit']
        if mode=='plan':
            for letters,codes in zip(x['letters'],x['options'],strict=True):
                assert all(tok.encode(a,add_special_tokens=False)==[i] for a,i in zip(letters,codes,strict=True))
        if mode=='math':
            assert all(tok.encode(t,add_special_tokens=False)+[tok.eos_token_id]==a for t,a in zip(x['texts'],x['alternatives'],strict=True))
    fn={'plan':plan,'speech':speak,'math':grade}[mode];size=4
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),(OUT/'answers.jsonl').open('x',encoding='utf8') as f:
        for start in range(0,len(tasks),size):
            m=tasks[start:start+size];answers=fn(net,tok,m)
            for j,(x,a) in enumerate(zip(m,answers,strict=True)):
                if mode=='plan' and start==0:a['reforced']=replay(net,tok,x,a)
                r=dict(key=x['key'],ids=x['ids'],**a)
                print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=f,flush=True)
            print(mode,start+len(m),'/',len(tasks),flush=True)
    save('done.json',dict(mode=mode,count=len(tasks),post=audit(),training=net.training,seed=cfg['seed'],
        peak=torch.cuda.max_memory_allocated(),api=0,updates=0,output=sha(OUT/'answers.jsonl')))
if __name__=='__main__':
    assert __debug__
    OUT.mkdir()
    try:work()
    except Exception:
        (OUT/'error.log').write_text(traceback.format_exc(),encoding='utf8')
        raise
