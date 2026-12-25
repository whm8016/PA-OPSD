"""GPU entry: frozen adapter, prompt-only single-item greedy forward."""
import os,sys,torch,json,hashlib,time,inspect
from pathlib import Path
from transformers import AutoTokenizer
from scripts.experiments.study_cards.plan_a.train import op,data,generate
from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
base,old,adapter=map(Path,sys.argv[1:4])
cfg=json.loads(Path('config.json').read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def log(z):return json.dumps(z,ensure_ascii=False)
def state(m):
    h=hashlib.sha256()
    count=0
    for name,p in m.named_parameters():
        if '.sft.' in name and 'lora_' in name:
            h.update(name.encode())
            h.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            count+=p.numel()
    assert count>0
    return dict(values=count,sha=h.hexdigest())
assert data.digest(adapter/'adapter_model.safetensors')==cfg['adapter']
assert data.digest(adapter/'adapter_config.json')==cfg['config']
assert op.verified_base(old/'pin',base)['base_revision']==cfg['base']
assert digest(Path(__file__))==cfg['entry']
assert digest(Path(inspect.getfile(generate)))=='8651d182d699822da9803e23d68e2351b193c9497b040bd5ea01ee01211ba64a'
assert digest(Path(inspect.getfile(op)))=='54296032c86c7c957e163a6441c6f2d1b4f7bd806c267afaa763860ace08f260'
assert digest(Path(inspect.getfile(op.baseline.new_student)))=='7549d55df28b7560a03c6f229ae085a33cacb67c874905643941800f8ab1565a'
assert cfg['limit'] in (384,512,768) and cfg['batch']==1 and cfg['updates']==0
assert 'max_new_tokens=192,' in inspect.getsource(generate)
limit=cfg['limit']
assert digest(Path("public.jsonl"))==cfg["data"]
if cfg["variant"]=="A":
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    torch.use_deterministic_algorithms(True)
torch.manual_seed(42)
t0=time.time()
out=Path('result');out.mkdir()
tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
model=op.baseline.new_student(base)
reduce_mlp_peak(model,training_only=cfg["variant"]=="A")
model.load_adapter(str(adapter),adapter_name='sft',is_trainable=False)
model.set_adapter('sft')
model.requires_grad_(False).eval()
assert model.active_adapter=='sft' and not model.training and not any(p.requires_grad for p in model.parameters())
before=state(model)
eos=model.generation_config.eos_token_id
stops={eos} if isinstance(eos,int) else set(eos or [tok.eos_token_id])
batch=data.read_jsonl(Path('public.jsonl'))
(out/'readout.py').write_bytes(Path(__file__).read_bytes())
(out/'inference_source.txt').write_text(inspect.getsource(op.baseline.new_student)+'\n'+inspect.getsource(op.ids)+'\n'+inspect.getsource(generate))
print('loaded',before,'n',len(batch),'eos',list(stops),flush=True)
with torch.inference_mode(),(out/'responses.jsonl').open('x',encoding='utf8') as f:
    for j,x in enumerate(batch,1):
        assert set(x)=={'id','i','arm','public','prompt','prediction'} and [m['role'] for m in x['public']]==['system','user']
        p=op.ids(tok,x['public'])
        assert p==x['prompt'] and len(p)+limit<=32768
        with torch.autocast('cuda',dtype=torch.bfloat16):
            inp=torch.tensor([p],device="cuda",dtype=torch.long)
            raw=model.generate(inp,attention_mask=torch.ones_like(inp),max_new_tokens=limit,do_sample=False,
                               pad_token_id=tok.eos_token_id,use_cache=True)
            assert torch.equal(raw[:,:len(p)],inp)
            y=raw[0,len(p):].tolist()
        assert 0<len(y)<=limit and not set(y[:-1])&stops and (len(y)==limit or y[-1] in stops)
        print(log(dict(id=x['id'],i=x['i'],arm=x['arm'],prediction=x['prediction'],prompt=p,tokens=y,
             content=tok.decode(y,skip_special_tokens=True),stopped=y[-1] in stops,elapsed=time.time()-t0)),file=f,flush=True)
        print('done',j,len(batch),'tokens',len(y),'seconds',round(time.time()-t0,1),flush=True)
after=state(model)
assert before==after and model.active_adapter=='sft' and all(p.grad is None for p in model.parameters())
assert data.digest(adapter/'adapter_model.safetensors')==cfg['adapter']
(out/'stats.json').write_text(log(dict(n=len(batch),updates=0,trainable=0,grad=0,before=before,after=after,base=cfg['base'],
    adapter=cfg['adapter'],source=digest(Path(__file__)),batch=1,limit=limit,stops=sorted(stops),seed=op.baseline.SEED,
    peak=torch.cuda.max_memory_allocated(),wall=time.time()-t0,torch=torch.__version__,device=torch.cuda.get_device_name())))
