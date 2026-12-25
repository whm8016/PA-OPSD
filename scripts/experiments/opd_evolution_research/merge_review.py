"""Exact duplication only, including across review waves, with a retained provenance link."""
from .common import *
from .facts import parse
def run(out,mask,table):
    info=read(use(mask,'info.json'))
    f=DATA/(table+'.txt')
    seen=rows(use(mask,'previous.jsonl'))
    text=f.read_text('utf8').rstrip()+'\n'
    text+=''.join(str(z['code'])+' '+z['tag']+('/'+z['why'] if z['why'] else '')+'\n' for z in seen)
    t=out/'all.txt';t.write_text(text,'utf8',newline='\n')
    tags=parse(t,info)
    assert len(tags)==info['different'] and len(seen)==info['known']
    lines(out/'samples.jsonl',[dict(code=k,tag=t,why=w) for k,(t,w) in tags.items()])
    write(out/'info.json',dict(sha=sha(t),source=sha(f),old=len(seen),new=len(tags)-len(seen),api=0))
    path=DATA/(table+'_all.txt')
    with path.open('xb') as z:z.write(t.read_bytes())
    print(len(tags),len(seen))
