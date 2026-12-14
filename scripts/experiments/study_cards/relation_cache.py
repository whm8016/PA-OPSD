"""Evaluate finite draft tree on frozen public and counterfactual inputs."""
from pathlib import Path
import argparse
import torch
import numpy as np
from transformers import AutoTokenizer
from .relation_opd import PIN,msg,ids,op,data,e

def run(smoke,out):
    out.mkdir()
    assert data.digest(Path('bundle.json'))==PIN
    pack=data.read_json(Path('bundle.json'))
    path=Path.home()/'opsd-bupt/models/qwen2.5-7b-instruct-a09a354'
    base=op.verified_base(Path('pin'),path)
    tok=e.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    model=e.model=op.baseline.new_student(path)
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    def codes(words,pre):
        assert all(len(enc(i))==1 and enc(pre+i)==enc(pre)+enc(i) for i in words)
        return [enc(i)[0] for i in words]
    plan,word=codes('NY','草稿：'),codes(['先','还记得'],'反馈：')
    suffix=enc('\n核实两题关系后，给学生的反馈：')
    def prefix(r,y,hide):
        return ids(tok,msg(dict(r,y=y),priv=y is not None,hide=hide))+enc('草稿：')
    def states(r,mode):
        p=prefix(r,None,mode=='text')
        assert p==prefix(dict(r,y=123),None,mode=='text')
        yield p
        for j in range(2):yield p+[plan[j]]+suffix
        if mode=='train':
            for y in [0,1]:
                for j in range(2):
                    yield prefix(r,y,False)+[plan[j]]+suffix
    block=model.get_base_model()
    @torch.no_grad()
    def forward(ps,check=False):
        w=max(map(len,ps));assert w<4096
        x=torch.full((len(ps),w),tok.eos_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(x)
        for i,p in enumerate(ps):
            x[i,-len(p):]=torch.tensor(p,device=x.device);mask[i,-len(p):]=1
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h=block.model(input_ids=x,attention_mask=mask,position_ids=(mask.cumsum(-1)-1).clamp_min(0),use_cache=False).last_hidden_state[:,-1:,:]
            logits=block.lm_head(h)[:,0,plan+word].float()
        if check:
            e.alphabet=plan+word
            torch.testing.assert_close(logits,e.logits(ps),rtol=0,atol=0)
        return h[:,0].float().cpu().numpy(),logits.cpu().numpy()
    with model.disable_adapter():
        for mode in ('train','dev','text'):
            rows=pack['train' if mode=='train' else 'dev'][:16 if smoke and mode=='train' else (4 if smoke else None)]
            groups=[list(states(r,mode)) for r in rows]
            p0=groups[0]
            with (out/(mode+'.jsonl')).open('x',encoding='utf8') as f:
                import json
                for r,g in zip(rows,groups):
                    print(json.dumps(dict(pair=r['pair'],prompts=g)),file=f)
            hiddens=[];scores=[]
            first=forward(p0,True)
            # Group by length to avoid a long candidate inflating every forward pass.
            items=sorted(enumerate([p for g in groups for p in g]),key=lambda t:len(t[1]))
            for i in range(0,len(items),12):
                chunk=items[i:i+12]
                h,l=forward([p for _,p in chunk])
                hiddens.extend(h);scores.extend(l)
                if i%300==0:print(mode,i,len(items),flush=True)
            idx=np.argsort([j for j,_ in items])
            states_out=np.array(hiddens)[idx].reshape(len(rows),len(p0),-1)[:,:3].copy()
            logits=np.array(scores)[idx].reshape(len(rows),len(p0),4)
            np.savez(out/(mode+'.npz'),features=states_out,logits=logits)
            end=forward(p0)
            assert all(np.array_equal(a,b) for a,b in zip(first,end))
            print(mode,'done',logits.shape,states_out.shape,flush=True)
    data.write_json(out/'receipt.json',dict(base=base['base_revision'],bundle=PIN,code=data.digest(Path(__file__)),source=data.digest(Path(__file__).with_name('relation_opd.py')),plan=plan,word=word,updates=0,files={p.name:data.digest(p) for p in out.iterdir()}))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    run(args.smoke,args.out)
