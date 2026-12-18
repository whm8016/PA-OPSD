"""Frozen causal states up through the last edited token's predictor."""
import torch,sys,time,json,hashlib
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
from safetensors.torch import save_file

def sha(f):
    with f.open("rb") as h:return hashlib.file_digest(h,'sha256').hexdigest()

def cpu():
    loc=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775'
    torch.set_num_threads(6)
    tok=AutoTokenizer.from_pretrained(loc,local_files_only=True)
    lm=AutoModelForCausalLM.from_pretrained(loc,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').eval().requires_grad_(False)
    return lm.model,lm.lm_head,tok,dict(base=loc.name,sha256=sha(loc/'model.safetensors'),threads=torch.get_num_threads(),torch=torch.__version__)

def data(root):
    return [json.loads(s) for sp in ['train','dev'] for s in (root/(sp+'.jsonl')).read_text('utf8').splitlines()]

def write(f,obj):
    with f.open('x',encoding='utf8') as h:json.dump(obj,h,ensure_ascii=False,indent=1,allow_nan=False)

@torch.inference_mode()
def extract(model,head,tok,meta,src,out,short):
    assert not any(x.requires_grad for x in model.parameters()) and not head.weight.requires_grad
    examples=data(src)
    if short:examples=examples[:4]+examples[43:47]
    meta.update(dtype=str(head.weight.dtype),device=str(head.weight.device),shape=list(head.weight.shape),code=sha(Path(__file__)),n=len(examples),inputs={sp:sha(src/(sp+'.jsonl')) for sp in ['train','dev']})
    write(out/'config.json',meta)
    save_file({'weight':head.weight.cpu().contiguous()},out/'head.safetensors')
    start=time.time()
    def seq(ids):return torch.tensor([ids],device=head.weight.device)
    for i,x in enumerate(examples):
        s=tok.apply_chat_template(x['public'],add_generation_prompt=True,tokenize=False)
        assert tok.encode(s,add_special_tokens=False)==x['prompt']
        p=x['prompt']+x['prefix']
        r=model(input_ids=seq(p),use_cache=True)
        past=r.past_key_values
        h=r.last_hidden_state[0,-1:]
        states={}
        for k,y in enumerate(x['edits']):
            z=tok.encode(x['texts'][k],add_special_tokens=False)
            assert x['prefix']+y==z[:len(z)-x['tail']]
            if len(y)>1:
                past.crop(len(p))
                assert past.get_seq_length()==len(p)
                follow=model(input_ids=seq(y[:-1]),past_key_values=past,use_cache=True)
                states[str(k)]=torch.cat([h,follow.last_hidden_state[0]])
            else:states[str(k)]=h.clone()
            assert states[str(k)].shape==(len(y),head.in_features)
            if i==0 or (short and i==4):
                direct=model(input_ids=seq(p+y[:-1]),use_cache=False).last_hidden_state[0,-len(y):]
                cos=torch.nn.functional.cosine_similarity(direct.float(),states[str(k)].float(),dim=1).min().item()
                a=head(direct).float();b=head(states[str(k)]).float()
                def value(z):return z.log_softmax(-1).gather(1,seq(y).T).mean().item()
                delta=abs(value(a)-value(b))
                print('direct',i,k,cos,delta,flush=True)
                assert cos>0.99 and delta<0.2
        dst=out/f"{x['split']}_{x['j']}.safetensors"
        save_file({k:t.contiguous().cpu().clone() for k,t in states.items()},dst)
        del r,past
        print(i+1,x['split'],x['j'],round(time.time()-start,2),flush=True)
    write(out/'done.json',{f.name:sha(f) for f in sorted(out.glob('*.safetensors'))})
if __name__=='__main__':
    root=Path(sys.argv[1])
    out=root/sys.argv[2]
    out.mkdir()
    extract(*cpu(),root/'input01',out,sys.argv[3]=='short')
