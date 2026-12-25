"""Small CPU deployment check with no known prefix, candidate answers or gold."""
import torch,sys,time,hashlib
from pathlib import Path
from safetensors.torch import load_file
from .cache import write,sha
from .fit import read
from ..tutor_handoff.pack import G,rows,write as lines
from transformers import AutoModelForCausalLM,AutoTokenizer
from ..study_cards.content_compare import generate

def forward_head(weight,adapter):
    def hook(module,inputs,output):
        h=inputs[0].float()
        z=h@weight.T
        if adapter is not None:
            h=h/h.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-8)
            z[...,adapter['vocab']]+=(h@adapter['A'])@adapter['B']
        return z
    return hook

@torch.inference_mode()
def run(root,out,short):
    out.mkdir()
    src=root/'fit01'
    receipt=read(src/'done.json')
    assert all(sha(src/k)==h for k,h in receipt['files'].items())
    assert not receipt['short']
    dev=rows(G.parent/'panel01/inputs/dev.jsonl')
    orig=rows(G/'generate/responses.jsonl')
    eligible=[i for i,r in enumerate(dev) if 'image_' not in r['public'][1]['content'].split('\n学情记录')[0]]
    assert len(eligible)==86
    chosen=sorted(eligible,key=lambda i:hashlib.sha256(('1216|'+dev[i]['id']).encode()).hexdigest())[:4 if short else 12]
    meta=dict(ids=[dev[i]['id'] for i in chosen],indices=[i+1 for i in chosen],train=sha(src/'done.json'),agreement=sha(root/'自由生成约定.md'),entry=sha(Path(__file__)),budget=192,batch=4,greedy=True)
    write(out/'config.json',meta)
    torch.set_num_threads(6)
    cfg=read(root/'full01/config.json')
    loc=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots'/cfg['base']
    assert sha(loc/'model.safetensors')==cfg['sha256']
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True)
    lm=AutoModelForCausalLM.from_pretrained(loc,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    weight=lm.lm_head.weight.float()
    t=time.time()
    paths={}
    for arm in ['base','ce','fixed','live']:
        adapter=None if arm=='base' else load_file(src/f'1216_{arm}.safetensors')
        hook=lm.lm_head.register_forward_hook(forward_head(weight,adapter))
        results=[]
        for off in range(0,len(chosen),4):
            group=chosen[off:off+4]
            p=[tok.encode(tok.apply_chat_template(dev[i]['public'],add_generation_prompt=True,tokenize=False),add_special_tokens=False) for i in group]
            assert p==[orig[i]['prompt'] for i in group]
            ys=generate(lm,p,tok,max_new_tokens=meta['budget'])
            for i,s,y in zip(group,p,ys,strict=True):
                assert dev[i]['id']==orig[i]['id'] and len(y)<=192
                results.append(dict(id=dev[i]['id'],j=i+1,prompt=s,tokens=y,content=tok.decode(y,skip_special_tokens=True),prediction=dev[i]['prediction']))
            print(arm,off+4,round(time.time()-t,1),flush=True)
        hook.remove()
        f=out/(arm+'.jsonl')
        lines(f,results)
        if not short:
            prior=root/'genshort01'
            assert read(prior/'done.json')[arm]==sha(prior/f.name)
            assert results[:4]==rows(prior/f.name)
        paths[arm]=sha(f)
    write(out/'done.json',paths)
if __name__=='__main__':
    root=Path(sys.argv[1]); run(root,root/sys.argv[2],sys.argv[3]=='short')
