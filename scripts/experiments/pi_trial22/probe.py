"""Paired, zero-update, no API. Artificial drafts never used for training."""
import sys, torch, json, hashlib
from pathlib import Path
from transformers import AutoTokenizer
from scripts.experiments.study_cards.plan_a.train import op, data
base,old,adapter=map(Path,sys.argv[1:4])
pin=sys.argv[4]
assert data.digest(adapter/'adapter_model.safetensors')==pin
assert data.digest(adapter/'adapter_config.json')==sys.argv[5]
assert op.verified_base(old/'pin',base)['base_revision'].startswith('a09a354')
out=Path('result');out.mkdir()
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
model=op.baseline.new_student(base)
model.load_adapter(str(adapter),adapter_name='sft',is_trainable=False)
model.set_adapter('sft')
model.requires_grad_(False).eval()
assert model.active_adapter=='sft' and not any(p.requires_grad for p in model.parameters())
def encode(s): return tok.encode(s,add_special_tokens=False)
labels=[encode(x) for x in ['A','B']]
assert all(len(x)==1 for x in labels)
inputs=data.read_jsonl(Path('data.jsonl'))
def batch_score(batch):
    w=max(map(len,batch))
    assert w<32768
    x=torch.full((len(batch),w),tok.eos_token_id,device='cuda',dtype=torch.long)
    m=torch.zeros_like(x)
    for j,p in enumerate(batch):
        x[j,-len(p):]=torch.tensor(p,device='cuda')
        m[j,-len(p):]=1
    y=model(input_ids=x,attention_mask=m,position_ids=(m.cumsum(-1)-1).clamp_min(0),logits_to_keep=1,use_cache=False).logits[:,0].float()
    return y[:,[v[0] for v in labels]].tolist()
with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16),(out/'results.jsonl').open('x') as f:
    for i,r in enumerate(inputs):
        a=encode(r['content'])+[tok.eos_token_id]
        scores={}
        for k,p in r['contexts'].items():
            prompt=op.ids(tok,p)
            assert len(prompt)+len(a)<32768
            v=op.logits(model,prompt,a)
            loss=torch.nn.functional.cross_entropy(v.float(),torch.tensor(a,device=v.device),reduction='none')
            assert torch.isfinite(loss).all()
            scores[k]=loss.tolist()
            del v,loss
        tests=r['tests']
        for j in range(0,len(tests),6):
            chunk=tests[j:j+6]
            ps=[op.ids(tok,t['messages']) for t in chunk]
            for t,logits in zip(chunk,batch_score(ps),strict=True):
                t['logits']=logits
                t['pick']='AB'[int(logits[1]>logits[0])]
                del t['messages']
        print(json.dumps(dict(id=r['id'],targets=a,loss=scores,tests=tests)),file=f,flush=True)
        if (i+1)%4==0:print(i+1,flush=True)
assert data.digest(adapter/'adapter_model.safetensors')==pin
(out/'stats.json').write_text(json.dumps(dict(n=len(inputs),updates=0,pin=pin,peak=torch.cuda.max_memory_allocated())))
