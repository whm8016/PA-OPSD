"""Offline device job. Read only the attested files. No examples from the sealed split."""
import os,sys,hashlib,json,zipfile,time
from pathlib import Path
from contextlib import nullcontext

import torch
from transformers import AutoTokenizer, __version__ as tv

start=time.time()
out=Path('result')
out.mkdir()
cfg=json.loads(Path('bind.json').read_text('utf8'))
arm,short=cfg['arm'],cfg['short']
assert __debug__ and os.environ['AUTO_POWEROFF']=='0' and os.environ['OPSD_EXPECTED_CARD']==cfg['uuid']
for name,h in cfg['sha'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h
with zipfile.ZipFile('code.zip') as z:
    assert all('..' not in n and not n.startswith('/') and n.endswith('.py') for n in z.namelist())
    z.extractall()
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
from scripts.experiments.study_cards.plan_a import train as tr
from scripts.experiments.study_cards.plan_a import warm
import deterministic as det

model,parent=map(Path,sys.argv[1:])
det.require_determinism()
assert warm.validate(parent)==cfg['parent'] and torch.cuda.is_bf16_supported()
torch.manual_seed(42)
def read(name):
    return [json.loads(l) for l in Path(name+'.jsonl').read_text('utf8').splitlines()]
def write(name,value):
    with (out/(name+'.json')).open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False)

tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
net=tr.op.baseline.new_student(model)
reduce_mlp_peak(net,training_only=True)
warm.initialize(net,parent)
for m in net.modules():
    if isinstance(m,torch.nn.Dropout):m.p=0.
params=[p for p in net.parameters() if p.requires_grad]
warm.audit(net,parent,initial=True)
assert len(params)==392 and tok.eos_token_id==151645
initial=det.fingerprint(params)
net.eval()
st=net.generation_config.eos_token_id
stops=[st] if isinstance(st,int) else list(st or [tok.eos_token_id])
assert tok.eos_token_id in stops
write('initial',dict(**initial,teacher=warm.validate(parent),stops=stops))
print('loaded',arm,short,time.time()-start,flush=True)

@torch.no_grad()
def generate(xs,raw):
    net.eval()
    limit=cfg['budget']['limit']
    size=cfg['budget']['batch']
    for i in range(0,len(xs),size):
        batch=xs[i:i+size]
        assert all(set(v)=={'id','prediction','public'} for v in batch)
        ps=[tr.op.ids(tok,v['public']) for v in batch]
        width=max(map(len,ps))
        assert width+limit<=32768
        inputs=torch.full((len(ps),width),tok.eos_token_id,device='cuda',dtype=torch.long)
        mask=torch.zeros_like(inputs)
        for j,p in enumerate(ps):
            inputs[j,-len(p):]=torch.tensor(p,device='cuda')
            mask[j,-len(p):]=1
        with (net.disable_adapter() if raw else nullcontext()),torch.autocast('cuda',dtype=torch.bfloat16):
            active={bool(m.disable_adapters) for m in net.modules() if hasattr(m,'lora_A') and hasattr(m,'disable_adapters')}
            assert active=={raw}
            seq=net.generate(inputs,attention_mask=mask,max_new_tokens=limit,do_sample=False,
                pad_token_id=tok.eos_token_id,use_cache=True)
        assert torch.equal(seq[:,:width],inputs)
        for v,p,s in zip(batch,ps,seq[:,width:].tolist(),strict=True):
            s=s[:next((k+1 for k,t in enumerate(s) if t in stops),len(s))]
            tr.append(out/'responses.jsonl',dict(id=v['id'],prediction=v['prediction'],prompt=p,tokens=s,
                content=tok.decode(s,skip_special_tokens=True),stop=s[-1] in stops,raw=raw))
        print('dev',i+len(batch),round(time.time()-start,2),flush=True)

n=0
norms={}
if arm=='p0':
    import device_probe
    device_probe.run(net,tok,read('p0'),out)
else:
    if arm not in ['raw','b0']:
        import learn
        n,norms=learn.run(net,tok,read('fit'),params,parent,out,cfg)
    generate(read('dev'),arm=='raw')
warm.audit(net,parent,initial=n==0)
final=det.fingerprint(params)
assert (final==initial)==(n==0) and torch.are_deterministic_algorithms_enabled()
write('done',dict(arm=arm,short=short,steps=n,params=len(params),parent=warm.validate(parent),
    norms=norms,initial=initial,final=final,peak=torch.cuda.max_memory_allocated(),seconds=time.time()-start,
    gpu=torch.cuda.get_device_name(),torch=torch.__version__,transformers=tv,seed=42,api=0,deterministic=True))
