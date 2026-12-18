"""Condition on exactly the common lead-in of both public quotes; no gold answers."""
from pathlib import Path
import sys,torch
from cf_choice import init,ids,b,ROOT,public,data
R3=Path('../cf_choice_20261214_r3')
PIN='aebe7298cdfad092179e2f788f8547af2cb0cb3ff074ab9025618d499c211bad'

def prefix(tok,hist):
    strings=['还记得“'+v.split(': ',1)[-1].replace('$','').strip()+'”那道题吗？' for v in hist]
    a,b=[tok.encode(s,add_special_tokens=False) for s in strings]
    j=next(i for i,(u,v) in enumerate(zip(a,b)) if u!=v)
    assert a[:j]==b[:j] and a[j]!=b[j]
    return a[:j],[a[j],b[j]]
def inputs(tok):
    msg=b.packet_rows(ROOT/'packet','train')[0]['public'][0]
    files=[('confirm',Path('public.json'))]
    assert data.digest(files[0][1])==PIN
    result=[]
    for label,path in files:
        rows=data.read_json(path)
        for z in rows:
            row={k:z[k] for k in ('now','id','history')}
            lead,opt=prefix(tok,row['history'])
            for masked in (False,):
                r=dict(row,now='（题目略）') if masked else row
                chat=public(r,msg)
                result.append(dict(group=label,id=z['id'],masked=masked,p=ids(tok,chat)+lead,lead=lead,opt=opt))
    assert len(result)==524
    result.sort(key=lambda v:-len(v["p"]))
    return result
def main(name,arms):
    out=Path(name);out.mkdir()
    m,tok,rev=init()
    rows=inputs(tok)
    data.write_json(out/'inputs.json',rows)
    cfg=dict(base=rev,pin=PIN,src=data.digest(Path(__file__)),adapters={},pilot={})
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for a in arms:
            if a=='base':assert a==arms[0]
            else:
                d=R3/a
                h=data.digest(d/'adapter/adapter_model.safetensors')
                assert h==data.read_json(d/'receipt.json')['sha']
                cfg['adapters'][a]=h
                m.load_adapter(d/'adapter',adapter_name=a)
                m.set_adapter(a)
                assert list(m.active_adapters)==[a]
            m.eval();result=[]
            for i in range(0,len(rows),32):
                sub=rows[i:i+32]
                width=max(len(r['p']) for r in sub)
                pad=[width-len(x['p']) for x in sub]
                seq=torch.tensor([[tok.eos_token_id]*n+x['p'] for n,x in zip(pad,sub)],device='cuda')
                mask=torch.tensor([[0]*n+[1]*len(x['p']) for n,x in zip(pad,sub)],device='cuda')
                v=m(input_ids=seq,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),logits_to_keep=1,use_cache=False).logits[:,0].float()
                opt=torch.tensor([x['opt'] for x in sub],device='cuda')
                vv=v.log_softmax(-1).gather(1,opt)
                if i==0:
                    direct=m(input_ids=torch.tensor([sub[0]['p']],device='cuda'),logits_to_keep=1,use_cache=False).logits[0,0].float().log_softmax(-1)[opt[0]]
                    cfg['pilot'][a]=(direct-vv[0]).abs().max().item()
                    assert cfg['pilot'][a]<.5
                result.extend(vv.tolist())
            data.write_json(out/(a+'.json'),result)
            data.write_json(out/'config.json',cfg)
            print(a,len(result),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
