"""Training-side screen on independent students and problems, before secondary training."""
from pathlib import Path
import json,sys,time,traceback
import torch
import probe_gpu as fr
from gpu import save,read,load,digest

@torch.no_grad()
def screen(net,tok,S,tasks,out):
    assert all(t['s']=='screen' and 'gold' not in t for t in tasks)
    for t in tasks:fr.render_check(tok,t)
    cfg=load(out/'config.json')
    del cfg['tokens']
    cfg.update(vocabulary=net.config.vocab_size,eos=151645,limit=36,training=False)
    save(out/'config.json',cfg)
    B=S['batch'];n=0;t0=time.monotonic()
    frozen=[(k,p._version,p.data_ptr()) for k,p in net.named_parameters()]
    for i in range(0,len(tasks),B):
        g=tasks[i:i+B]
        for rep in range(4):
            dseed=71000+100*i+rep
            torch.manual_seed(dseed)
            ds=fr.draft(net,tok,[t['head']['P'] for t in g],rep>0)
            records=[dict(i=t['i'],q=t['q'],rep=rep,dseed=dseed,draft=d,raw=fr.decode(tok,d),views={})
                  for t,d in zip(g,ds)]
            for key in S['views']:
                head=[fr.review(t,d,key) for t,d in zip(g,ds)]
                for random in (False,True):
                    seed=81000+100*i+rep
                    torch.manual_seed(seed)
                    review=fr.draft(net,tok,head,random)
                    for line,h,r in zip(records,head,review):
                        row=line['views'].setdefault(key,dict(head=h))
                        row['sample' if random else 'greedy']=dict(seed=seed,tokens=r,text=fr.decode(tok,r))
                        n+=1
            for row in records:fr.pg.append(out/'samples.jsonl',row)
            print(i+len(g),rep,n,round(time.monotonic()-t0,2),flush=True)
    assert frozen==[(k,p._version,p.data_ptr()) for k,p in net.named_parameters()]
    assert all(p.grad is None and not p.requires_grad for p in net.parameters())
    save(out/'done.json',dict(n=len(tasks),reviews=n,base=S['base'],steps=0,api=0,peak=torch.cuda.max_memory_allocated()))

if __name__=='__main__':
    out=Path('result');out.mkdir()
    save(out/'status.json',dict(status='running'))
    try:
        model,tok,spec=fr.pg.initialize(out,Path(sys.argv[1]))
        screen(model,tok,spec,[json.loads(s) for s in read('tasks.jsonl').splitlines()],out)
        save(out/'status.json',dict(status='done'))
    except BaseException:
        save(out/'status.json',dict(status='failed',error=traceback.format_exc()))
        raise
