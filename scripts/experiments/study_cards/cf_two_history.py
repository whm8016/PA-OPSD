"""Apply frozen evidence writers to the same two real records in opposite order."""
from pathlib import Path
import sys
import cf_intro_check as check

INPUT='44b57578f46480bfe3ec86f2a89e23ed4c1c7f6b22dc0b0877bb190901d6abc5'
def public(r,sysmsg):
    a,b=r['history']
    assert set(r)=={'history','now','id'} and a!=b
    h='有两道。请自行选择对本题最有帮助的一道，只引用这一道。\n'+a+'\n'+b
    return check.prompt(r['now'],h,'Transfer Deficit',sysmsg)

def run(name,arms,pilot=False):
    import torch
    data=check.data
    inp=Path('interfere.json')
    assert data.digest(inp)==INPUT
    rows=data.read_json(inp)
    assert len(rows)==800
    for x,y in zip(rows[::2],rows[1::2],strict=True):
        assert x['now']==y['now'] and x['history']==y['history'][::-1]
    if pilot:rows=rows[:32]
    out=Path(name);out.mkdir()
    m,tok,rev=check.init()
    sysmsg=check.b.packet_rows(check.ROOT/'packet','train')[0]['public'][0]
    pp=[check.ids(tok,public(r,sysmsg)) for r in rows]
    assert max(map(len,pp))+48<=32768
    for r,p in zip(rows,pp,strict=True):check.write(out/'prompts.jsonl',dict(id=r['id'],prompt=p))
    cfg=dict(pin=INPUT,revision=rev,max_tokens=48,batch=32,greedy=True,source=data.digest(Path(__file__)),adapters={},pilot=pilot)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for arm in arms:
            if arm=='base':
                assert arms[0]==arm
            else:
                d=Path('../cf_bridge_20261214_r1/cf_42') if arm=='older' else Path(arm)
                h=data.digest(d/'adapter/adapter_model.safetensors')
                assert h==data.read_json(d/'receipt.json')['sha']
                cfg['adapters'][arm]=h
                m.load_adapter(d/'adapter',adapter_name=arm)
                m.set_adapter(arm)
            m.eval()
            for i in range(0,len(pp),32):
                ps=pp[i:i+32];w=max(map(len,ps))
                x=torch.tensor([[tok.eos_token_id]*(w-len(p))+p for p in ps],device='cuda')
                mask=torch.tensor([[0]*(w-len(p))+[1]*len(p) for p in ps],device='cuda')
                seq=m.generate(x,attention_mask=mask,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
                for r,s in zip(rows[i:i+32],seq[:,w:].tolist(),strict=True):
                    text=tok.decode(s,skip_special_tokens=True)
                    assert text.strip()
                    check.write(out/(arm+'.jsonl'),dict(id=r['id'],tokens=s,content=text))
                if i%128==0:print(arm,i+len(ps),flush=True)
            cfg['peak']=torch.cuda.max_memory_allocated()
            data.write_json(out/'config.json',cfg)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:],sys.argv[1].startswith('pilot'))
