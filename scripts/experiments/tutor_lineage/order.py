"""No-update position stress test. No added history, no edits to generated text."""
import sys,torch
from pathlib import Path
import engine as e
from task import read,write,digest,rows,add,change,split,H,q,facts

def place(r,h,view):
    hist=split(r)[1][H]
    j=next(i for i,t in enumerate(hist) if q(t)==h)
    assert h in facts(r)[1]|facts(r)[2]
    if view=='native':return r
    rest=hist[:j]+hist[j+1:]
    new=change(r,[hist[j]]+rest if view=='first' else rest+[hist[j]])
    assert facts(new)==facts(r)
    return dict(new,prompt=e.op.ids(e.tok,new['public']))

@torch.no_grad()
def inspect(data,tag):
    # Same phrase as training, stopping one token before polarity. No answer is provided.
    examples=[]
    for v in data:
        ids=e.tok.encode('小同学，之前的['+v['h']+']你做',add_special_tokens=False)
        assert e.tok.decode(ids)=='小同学，之前的['+v['h']+']你做'
        examples.append(v['prompt']+ids)
    for j in range(0,len(data),8):
        a,m=e.pack(examples[j:j+8])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=e.net(input_ids=a,attention_mask=m,position_ids=(m.cumsum(1)-1).clamp_min(0),
                  logits_to_keep=1,use_cache=False).logits[:,-1].float()
        for r,s in zip(data[j:j+8],z,strict=True):
            assert torch.isfinite(s).all()
            add(e.O/(tag+'_gap.jsonl'),dict(i=r['i'],h=r['h'],gap=float(s[32664]-s[106670]),
                top=int(s.argmax()),p=s.softmax(-1)[[32664,106670]].tolist()))

def run():
    assert __debug__ and sys.argv[1].startswith('order')
    e.load()
    fit=Path('../fit01/result')
    assert read(fit/'done.json')['smoke']==False
    assert read(fit/'config.json')['input']==digest(e.D/'manifest.json')
    dev=rows(e.D/'dev.jsonl')
    pairs=rows(e.D/'dev_pairs.jsonl')
    assert len(pairs)==22
    sources={'parent':e.WEIGHT}
    for name in ['live1','live2','live3','frozen3','once3','plain3']:
        rec=read(fit/(name+'_receipt.json'))
        assert rec['steps']==6*int(name[-1]) and digest(fit/name/e.W)==rec['sha']
        sources[name]=rec['sha']
    write(e.O/'setup.json',dict(steps=0,sources=sources,bs=16,limit=48,entry=digest(__file__)))
    panels={}
    for view in ['native','first','last']:
        part=[]
        for pr in pairs:
            for side,slot in [('no',2),('yes',1)]:
                r=dev[pr[side]-1]
                assert pr['h'] in facts(r)[slot] and pr['current']==facts(r)[0]
                new=place(r,pr['h'],view)
                assert new['prompt']==e.op.ids(e.tok,new['public'])
                part.append(dict(new,h=pr['h']))
        panels[view]=part
        write(e.O/(view+'.json'),part)
    for model in sources:
        path=e.START if model=='parent' else fit/model
        e.restore(path)
        for view,part in panels.items():
            tag=model+'_'+view
            e.infer(part,tag,limit=48,bs=16)
            inspect(part,tag)
        e.audit(path,True)
    write(e.O/'done.json',dict(steps=0,hashes={f.name:digest(f) for f in e.O.glob('*.json*')}))

if __name__=='__main__':run()
