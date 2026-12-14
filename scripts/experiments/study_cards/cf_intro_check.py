"""Frozen XES evidence switching check. No labels are uploaded."""
from pathlib import Path
import sys,torch
from cf_intro import data,init,b,prompt,ids,ROOT,write
PIN='df1e89815c347ece2ecab201b98c29595fbf27a142c687b6b1dc743e70f8b3f3'
def run(name,arms):
    assert data.digest(Path('additional.json'))==PIN
    rows=data.read_json(Path('additional.json'))
    assert len(rows)==804
    out=Path(name);out.mkdir()
    m,tok,rev=init()
    sysmsg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    pp=[ids(tok,prompt(r['now'],r['old'],'Transfer Deficit',sysmsg)) for r in rows]
    width=max(map(len,pp))
    assert width+48<=32768
    for r,p in zip(rows,pp,strict=True):write(out/'prompts.jsonl',dict(id=r['id'],prompt=p))
    cfg=dict(pin=PIN,revision=rev,max_tokens=48,batch=32,width=width,greedy=True,source=data.digest(Path(__file__)),adapters={})
    def gen(ps):
        w=max(map(len,ps))
        x=torch.tensor([[tok.eos_token_id]*(w-len(p))+p for p in ps],device='cuda')
        mask=torch.tensor([[0]*(w-len(p))+[1]*len(p) for p in ps],device='cuda')
        y=m.generate(x,attention_mask=mask,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
        return y[:,w:].tolist()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        for arm in arms:
            if arm=='base':assert arms[0]==arm
            else:
                d=Path('../cf_bridge_20261214_r1/cf_42') if arm=='older' else Path(arm)
                h=data.digest(d/'adapter/adapter_model.safetensors')
                assert h==data.read_json(d/'receipt.json')['sha']
                cfg['adapters'][arm]=h
                m.load_adapter(d/'adapter',adapter_name=arm)
                m.set_adapter(arm)
            m.eval()
            if arm==arms[0]:
                demo=gen(pp[:32])
                assert len(demo)==32
                data.write_json(out/'pilot.json',demo)
            for i in range(0,len(pp),32):
                z=gen(pp[i:i+32])
                if i==0 and arm==arms[0]:assert demo==z
                for r,s in zip(rows[i:i+32],z,strict=True):
                    write(out/(arm+'.jsonl'),dict(id=r['id'],tokens=s,content=tok.decode(s,skip_special_tokens=True)))
                if i%128==0:print(arm,i+len(z),flush=True)
            cfg['peak']=torch.cuda.max_memory_allocated()
            data.write_json(out/'config.json',cfg)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
