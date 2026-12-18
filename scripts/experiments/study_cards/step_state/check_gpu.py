"""Independent, uncached evaluation of teacher actions on recorded on-policy prefixes."""
from pathlib import Path
import torch,json,sys
import policy_gpu as policy
import train_policy as train

@torch.no_grad()
def run():
    p=Path('result');p.mkdir()
    policy.save(p/'status.json',dict(status='running'))
    net,tok,s=policy.initialize(p,Path(sys.argv[1]))
    tasks=[json.loads(v) for v in policy.read('tasks.jsonl').splitlines()]
    assert len(tasks)==s['n'] and len(tasks)%4==0
    fixed=train.teacher_id(net)
    for i in range(0,len(tasks),4):
        chunk=tasks[i:i+4]
        for r in chunk:
            assert tok.apply_chat_template(r['chat'],tokenize=True,add_generation_prompt=True)==r['ids']
            assert all(t in domain for t,domain in zip(r['prefix'],policy.SETS[:2],strict=True))
        z=train.read_z(net,tok,chunk,[r['prefix'] for r in chunk])
        for r,v in zip(chunk,z.tolist(),strict=True):
            policy.append(p/'audit.jsonl',dict(i=r['i'],order=r['order'],model=r['model'],arm=r['arm'],z=v))
        if i%120==0:print(i,len(tasks),flush=True)
    assert fixed==train.teacher_id(net) and all(not v.requires_grad and v.grad is None for v in net.parameters())
    policy.save(p/'done.json',dict(n=len(tasks),base=s['base'],updates=0,api=0,peak=torch.cuda.max_memory_allocated()))
    policy.save(p/'status.json',dict(status='done'))
if __name__=='__main__':run()
