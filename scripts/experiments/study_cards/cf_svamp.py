"""Cross-language check. The model has no access to pairing, types, answers or equations."""
import sys,torch,time
from pathlib import Path
from cf_choice import data,init,ids,write
from cf_math_clean import public
PARENT=Path('../cf_math_20261214_r5')
PIN='851c7049e273dc20ede707e86dcd8c267abeed30a0626b259a8e2cc32e44bb53'

def predict(m,tok,rows):
    w=max(len(z['p']) for z in rows)
    assert w+48<=32768
    x=torch.full((len(rows),w),tok.eos_token_id,device='cuda',dtype=torch.long)
    mask=torch.zeros_like(x)
    for j,z in enumerate(rows):
        p=z['p'];x[j,-len(p):]=torch.as_tensor(p,device='cuda');mask[j,-len(p):]=1
    y=m.generate(x,attention_mask=mask,max_new_tokens=48,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
    for z,v in zip(rows,y[:,w:].tolist(),strict=True):
        yield dict(id=z['id'],tokens=v,content=tok.decode(v,skip_special_tokens=True))
def run(name,arms):
    out=Path(name);out.mkdir()
    m,tok,rev=init()
    assert data.digest(Path('public.json'))==PIN
    rows=[]
    for z in data.read_json(Path('public.json')):
        chat=public(z)
        rows.append(dict(id=z['id'],chat=chat,p=ids(tok,chat)))
    assert len(rows)==len({r['id'] for r in rows})==1000
    rows.sort(key=lambda r:-len(r['p']))
    data.write_json(out/'inputs.json',rows)
    cfg=dict(source=data.digest(Path(__file__)),pin=PIN,base=rev,adapters={},limit=48,batch=32,
             prompt=data.digest(PARENT/'cf_math_clean.py'))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for a in arms:
            if a=='cleanBase':assert a==arms[0]
            else:
                d=PARENT/a
                h=data.digest(d/'adapter/adapter_model.safetensors')
                assert h==data.read_json(d/'receipt.json')['sha']
                m.load_adapter(d/'adapter',adapter_name=a)
                m.set_adapter(a)
                assert list(m.active_adapters)==[a]
                cfg['adapters'][a]=h
            m.eval()
            pilot=list(predict(m,tok,rows[:32]))
            data.write_json(out/(a+'_pilot.json'),pilot)
            assert any(x['content'] for x in pilot)
            start=time.time()
            for i in range(0,len(rows),32):
                sub=list(predict(m,tok,rows[i:i+32]))
                if not i:assert sub==pilot
                for x in sub:write(out/(a+'.jsonl'),x)
                print(a,i+len(sub),round(time.time()-start,1),flush=True)
            data.write_json(out/'config.json',cfg)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
