"""Finite three-action policy evaluation. Cache all 13 legal prefixes and archive ordinary greedy separately."""
import math,time,re,json,sys
from pathlib import Path
import torch
import policy_gpu as policy
import train_policy as train
import v3
from safetensors.torch import load_file

@torch.no_grad()
def lattice(net,tok,tasks,dest,batch,smoke=False):
    net.eval()
    stamp=time.monotonic()
    for j in range(0,len(tasks),batch):
        chunk=tasks[j:j+batch]
        p=[r['ids'] for r in chunk];n=len(chunk)
        ids,mask,pos=policy.tensors(p,tok.pad_token_id)
        cache=None;nodes=[];err=0.
        for k,legal in enumerate(policy.SETS):
            out=net(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=True,logits_to_keep=1,past_key_values=cache)
            cache=out.past_key_values
            z=out.logits[:,0].float()
            a=z[:,list(legal)]
            extra=torch.stack([z.softmax(-1)[:,list(legal)].sum(-1),z.argmax(-1).float()],dim=-1)
            nodes.append(torch.cat([a,extra],dim=-1).reshape(n,3**k,5))
            if k!=2:
                count=a.size(0)
                cache.batch_repeat_interleave(3)
                ids=torch.tensor(list(legal),device='cuda').repeat(count).view(-1,1)
                pos=pos[:,-1:].repeat_interleave(3,dim=0)+1
                mask=torch.cat((mask.repeat_interleave(3,dim=0),torch.ones_like(ids)),dim=1)
        del cache,out
        if smoke and j==0:
            # Independently compare all nine two-token prefixes against a full uncached teacher-forced readout.
            for a in range(3):
                for b in range(3):
                    scores=train.read_z(net,tok,chunk,[[16+a,15+b,15] for _ in chunk])
                    target=torch.stack([nodes[0][:,0,:3],nodes[1][:,a,:3],nodes[2][:,a*3+b,:3]],dim=1)
                    err=max(err,float((scores-target).abs().max().item()))
            assert err<=1.,err
        v=torch.cat(nodes,dim=1).tolist()
        for r,x in zip(chunk,v,strict=True):
            policy.append(dest,dict(i=r['i'],order=r['order'],arm=r['arm'],n=len(r['ids']),nodes=x,check=err if smoke and j==0 else None))
        if j%(batch*16)==0 or j+batch>=len(tasks):
            print(dest.stem,j+n,round(time.monotonic()-stamp,1),round(err,4),flush=True)

def measure(net,tok,tasks,path,spec):
    assert not path.exists()
    path.mkdir()
    if spec.get('greedy',True):policy.evaluate(net,tok,tasks,path/'greedy.jsonl',batch=12)
    if spec.get('lattice',True):lattice(net,tok,tasks,path/'tree.jsonl',spec['branch_batch'],spec['smoke'])

def run(model):
    root=Path('result');root.mkdir()
    policy.save(root/'status.json',dict(status='running'))
    base,tok,spec=policy.initialize(root,model)
    tasks=[json.loads(z) for z in policy.read('tasks.jsonl').splitlines()]
    assert len(tasks)==spec['n']
    assert len({(x['i'],x['order'],x['arm']) for x in tasks})==len(tasks)
    for t in tasks:
        assert set(t)=={'i','order','arm','chat','ids'}
        assert tok.apply_chat_template(t['chat'],tokenize=True,add_generation_prompt=True)==t['ids']
    shared=[t for t in tasks if t['arm']=='public']
    teachers=[t for t in tasks if t['arm']!='public']
    assert not teachers or spec['mode'] in ('validate','screen')
    net,parameters=train.wrap(base,4,42)
    fixed=train.teacher_id(net)
    starts={}
    for tag,ckpt in spec['models'].items():
        assert re.fullmatch('[a-z0-9_]+',tag)
        if ckpt=='base':
            with v3.base_teacher_forward(net):measure(net,tok,shared,root/tag,spec)
            starts[tag]='base'
            continue
        assert re.fullmatch('[a-z0-9_]+',ckpt['remote']) and re.fullmatch('[a-z0-9_]+',ckpt['arm'])
        src=Path('..')/ckpt['remote']/'result'/ckpt['arm']/'adapter_model.safetensors'
        assert policy.digest(src)==ckpt['sha']
        start=load_file(str(src));train.restore(net,start)
        starts[tag]=train.sha_state(start)
        assert starts[tag]==ckpt['state']
        measure(net,tok,shared,root/tag,spec)
        assert starts[tag]==train.sha_state(train.cpu_state(net))
        assert fixed==train.teacher_id(net)
        torch.cuda.empty_cache()
    if teachers:
        with v3.base_teacher_forward(net):measure(net,tok,teachers,root/'teacher',spec)
    assert fixed==train.teacher_id(net) and not any(v.grad is not None for v in net.parameters())
    policy.save(root/'done.json',dict(n=len(tasks),api=0,base=spec['base'],updates=0,models=starts,
        shared=len(shared),teachers=len(teachers),fixed=True,peak=torch.cuda.max_memory_allocated()))
    policy.save(root/'status.json',dict(status='done'))

if __name__=='__main__':run(Path(sys.argv[1]))
