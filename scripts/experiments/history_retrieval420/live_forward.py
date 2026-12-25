"""Run deployed frozen SFT on public prompts, no teacher, one pass."""
from pathlib import Path
import sys,json,torch
from transformers import AutoTokenizer
from scripts.experiments.study_cards.plan_a.train import op,generate,data
base,old=map(Path,sys.argv[1:3])
n=int(sys.argv[3])
adapter=old/'sft420/adapter'
assert data.digest(adapter/'adapter_model.safetensors')==sys.argv[4]
r=Path('result');r.mkdir()
assert op.verified_base(old/'pin',base)['base_revision'].startswith('a09a354')
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
model=op.baseline.new_student(base)
model.load_adapter(adapter,adapter_name='sft',is_trainable=False)
model.set_adapter('sft')
model.requires_grad_(False).eval()
batch=data.read_jsonl(Path('public.jsonl'))[:n]
with torch.inference_mode(),(r/'answers.jsonl').open('x') as stream:
    for i in range(0,n,4):
        sub=batch[i:i+4]
        assert all(set(x)=={'id','prediction','public'} for x in sub)
        ps=[op.ids(tok,x['public']) for x in sub]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            ys=generate(model,ps,tok)
        for x,p,y in zip(sub,ps,ys,strict=True):
            print(json.dumps(dict(id=x['id'],prediction=x['prediction'],prompt=len(p),length=len(y),tokens=y,text=tok.decode(y,skip_special_tokens=True)),ensure_ascii=False),file=stream,flush=True)
        print(i+4,torch.cuda.max_memory_allocated(),flush=True)
