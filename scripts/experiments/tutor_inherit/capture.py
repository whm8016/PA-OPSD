from pathlib import Path
import engine as e
from task import read,rows,write,digest
import torch
def collect(split):
    items=rows(e.D/(split+'.jsonl'))
    assert all(e.op.ids(e.tok,t['public'])==t['prompt'] for t in items)
    found=e.infer(items,'before_'+split,limit=192,bs=4)
    assert all(a['id']==r['id'] and a['prompt']==r['prompt'] for a,r in zip(items,found,strict=True))
if __name__=='__main__':
    e.load()
    collect('train');collect('dev')
    e.audit(e.START,True)
    write(e.O/'done.json',dict(updates=0,source=e.WEIGHT,peak=torch.cuda.max_memory_allocated(),hashes={f.name:digest(f) for f in e.O.glob('*.jsonl')}))
