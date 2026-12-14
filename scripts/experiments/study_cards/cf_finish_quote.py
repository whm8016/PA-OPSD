"""Continue only the incomplete initial sentences. Never resample an issued token."""
from cf_choice import init,data,DEV
from cf_train import write
from pathlib import Path
import torch,sys,re
def cut(t):return re.split(r'[。？！\n]|这次|这回|现在|本题',t)[0]
def run(folder,arms):
    out=Path(folder);out.mkdir()
    m,tok,rev=init()
    end=m.generation_config.eos_token_id
    if isinstance(end,int):end=[end]
    assert data.digest(Path('evaluation.json'))==DEV
    conf=dict(source=data.digest(Path(__file__)),base=rev,dev=DEV,eos=end,arms={})
    def extend(batch):
        pp=[r['p']+r['tokens'] for r in batch]
        w=max(map(len,pp));assert w+144<=32768
        x=torch.tensor([[tok.eos_token_id]*(w-len(p))+p for p in pp],device='cuda')
        mask=torch.tensor([[0]*(w-len(p))+[1]*len(p) for p in pp],device='cuda')
        y=m.generate(x,attention_mask=mask,max_new_tokens=144,do_sample=False,pad_token_id=tok.eos_token_id,use_cache=True)
        result=[]
        for r,t in zip(batch,y[:,w:].tolist(),strict=True):
            i=next((k+1 for k,j in enumerate(t) if j in end),len(t))
            tokens=r['tokens']+t[:i]
            result.append(dict(id=r['id'],tokens=tokens,content=tok.decode(tokens,skip_special_tokens=True)))
        return result
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        demo=False
        for arm in arms:
            d=Path(arm)
            path=d/'readout.jsonl'
            rr=list(data.read_jsonl(path))
            assert len(rr)==240 and all(len(r['tokens'])<=48 for r in rr)
            rows=[r for r in rr if cut(r['content'])==r['content'] and not any(x in end for x in r['tokens'])]
            assert all(len(r['tokens'])==48 and tok.decode(r['tokens'],skip_special_tokens=True)==r['content'] for r in rows)
            h=None
            if arm not in ['base','quote']:
                h=data.digest(d/'adapter/adapter_model.safetensors')
                assert h==data.read_json(d/'receipt.json')['sha']
                m.load_adapter(d/'adapter',adapter_name=arm)
                m.set_adapter(arm)
            else:assert all(k in ['base','quote'] for k in conf['arms'])
            m.eval()
            conf['arms'][arm]=dict(pin=data.digest(path),sha=h,n=len(rows))
            (out/(arm+'.jsonl')).touch(exist_ok=False)
            for i in range(0,len(rows),24):
                batch=rows[i:i+24]
                if not demo:
                    pilot=extend(batch)
                    data.write_json(out/'pilot.json',pilot)
                values=extend(batch)
                if not demo:
                    assert values==pilot
                    demo=True
                for v in values:write(out/(arm+'.jsonl'),v)
                print(arm,i+len(batch),flush=True)
            data.write_json(out/'config.json',conf)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
