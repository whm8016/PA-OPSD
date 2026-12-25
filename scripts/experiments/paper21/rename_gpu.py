"""Paired original and permuted history IDs. No optimizer."""
import os,sys,time,json,torch
from pathlib import Path
from zipfile import ZipFile
from priorload import read,sha,load_weights,check
from transformers import AutoTokenizer
out=Path('result')
out.mkdir()
cfg=read('bind.json')
assert cfg['steps']==0 and cfg['arm']=='b1' and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
for f,h in cfg['sha'].items():assert sha(f)==h
with ZipFile('code.zip') as z:
    assert all('..' not in n and n.endswith('.py') and not n.startswith('/') for n in z.namelist())
    z.extractall()
from scripts.experiments.study_cards.plan_a import train as tr,warm
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
model,parent=map(Path,sys.argv[1:])
assert warm.validate(parent)==cfg['parent']
tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)
net=tr.op.baseline.new_student(model)
reduce_mlp_peak(net,training_only=True)
warm.initialize(net,parent)
warm.audit(net,parent,initial=True)
src=load_weights(net,tr,warm,parent,cfg['model'])
net.requires_grad_(False)
data=[json.loads(l) for l in Path('panel.jsonl').read_text('utf8').splitlines()]
assert len(data)==140
if cfg['smoke']:data=data[:12]
with torch.inference_mode():
    for start in range(0,len(data),12):
        batch=data[start:start+12]
        for key in ('original','renamed'):
            ps=[tr.op.ids(tok,x[key]['public']) for x in batch]
            assert ps==[x[key]['prompt'] for x in batch]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                seq=tr.generate(net,ps,tok)
            for x,p,s in zip(batch,ps,seq,strict=True):
                tr.append(out/(key+'.jsonl'),dict(id=x['id'],prediction=x['prediction'],prompt=p,tokens=s,content=tok.decode(s,skip_special_tokens=True)))
            print(start,key,flush=True)
check(net,src)
(out/'done.json').write_text(json.dumps(dict(n=len(data),steps=0,model=cfg['model'],api=0)),encoding='utf8')
