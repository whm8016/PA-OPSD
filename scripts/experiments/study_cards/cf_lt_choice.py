"""Full feedback, no judge. Public messages for all students with mixed candidate labels."""
from pathlib import Path
import sys,torch
from cf_choice import data,init,ROOT,ids,b
from cf_public import prompt
from cf_train import write
PIN='3a173ffb8261214e9dda2d491e406c2872dae966f2307e4c9dc0cfc1118a4b91'

def run(name,arms):
    src=Path('lt.json')
    assert data.digest(src)==PIN
    out=Path(name);out.mkdir()
    m,tok,rev=init()
    sysmsg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    allrows=[]
    for r in data.read_json(src):
        assert set(r)=={'id','history','now','prediction'}
        a,c=r['history']
        info='有两道。请自行选择对本题最有帮助的一道，只引用这一道。\n'+a+'\n'+c
        chat=prompt(r['now'],info,r['prediction'],sysmsg)
        p=ids(tok,chat)
        assert len(p)+192<=32768
        z=dict(id=r['id'],chat=chat,p=p)
        allrows.append(z);write(out/'prompts.jsonl',z)
    assert len(allrows)==40
    cfg=dict(pin=PIN,revision=rev,max_tokens=192,batch=16,greedy=True,source=data.digest(Path(__file__)),adapters={})
    def gen(rows):
        pp=[x['p'] for x in rows]
        w=max(map(len,pp))
        x=torch.tensor([[tok.eos_token_id]*(w-len(p))+p for p in pp],device='cuda')
        mask=torch.tensor([[0]*(w-len(p))+[1]*len(p) for p in pp],device='cuda')
        y=m.generate(x,attention_mask=mask,max_new_tokens=192,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
        res=[]
        ends=m.generation_config.eos_token_id
        if isinstance(ends,int):ends=[ends]
        for r,seq in zip(rows,y[:,w:].tolist(),strict=True):
            end=next((i+1 for i,z in enumerate(seq) if z in ends),len(seq))
            res.append(dict(id=r['id'],tokens=seq[:end],content=tok.decode(seq[:end],skip_special_tokens=True)))
        return res
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for arm in arms:
            if arm=='base':assert arm==arms[0]
            else:
                d=Path(arm)
                h=data.digest(d/'adapter/adapter_model.safetensors')
                assert h==data.read_json(d/'receipt.json')['sha']
                cfg['adapters'][arm]=h
                m.load_adapter(d/'adapter',adapter_name=arm)
                m.set_adapter(arm)
            m.eval()
            if arm==arms[0]:
                pilot=gen(allrows[:16])
                assert all(x['content'].strip() for x in pilot)
                data.write_json(out/'pilot.json',pilot)
            for i in range(0,40,16):
                rows=gen(allrows[i:i+16])
                if i==0 and arm==arms[0]:assert pilot==rows
                for x in rows:write(out/(arm+'.jsonl'),x)
                print(arm,i+len(rows),flush=True)
            data.write_json(out/'config.json',cfg)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
