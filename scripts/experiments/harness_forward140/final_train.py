"""Launch paired protocol from base with an independent reset after a real update."""
from .common import *
from ..history_retrieval420 import live_gpu as gpu,live_train
import sys,ctypes
from statistics import mean
out=Path(sys.argv[1]);R=out.parent
port=int(sys.argv[2]);tag=sys.argv[3]
pack=R/sys.argv[4];d=pack/'v4'
pin=read(pack/'verified.json')
assert not ctypes.windll.kernel32.GetConsoleWindow()
def bind(R,port):
    access=read(R/'access01/status.json')[str(port)]
    uuid=gpu.device(port)
    assert access['connected'] and access['device']==uuid
    gpu.device=lambda q:uuid if q==port else None
    gpu.ROOT=R;gpu.FOLDER='opsd-bupt/runs/'+R.name
    return uuid
uuid=bind(R,port)
assert sha(d/'runner.py')==pin['code'] and sha(d/'manifest.json')==pin['manifest'] and sha(d/'tokens.jsonl')==pin['labels']
for k,v in read(d/'manifest.json')['hashes'].items():assert sha(d/(k+'.jsonl'))==v
files={k:d/k for k in ['runner.py','manifest.json','sft420.jsonl','dev.jsonl']}
dump(out/'plan.json',dict(port=port,uuid=uuid,pack=pin,entry=sha(Path(__file__)),tag=tag,formal_reset=True))
target=rows(d/'tokens.jsonl')
for mode in ['smoke','formal']:
    name=tag+'_'+mode
    cmd=f'{gpu.PY} -B -u runner.py --model {gpu.BASE} --pin {gpu.OLD}/pin --inputs . --arm sft420 --mode {mode} --seed 42 --out result'
    if mode=='formal':
        assert read(R/(tag+'_smoke')/'checked.json')['updates']==1
        cmd+=f' --previous ../{tag}_smoke/result'
    print('launch',name,flush=True)
    p=gpu.launch(port,name,files,cmd)
    live_train.verify(p,d,mode=='smoke')
    cfg=read(p/'config.json')
    previous=read(CTRL/'config.json')
    assert all(cfg[x]==previous[x] for x in ['lr','batch','seed','init_seed','base','code'])
    n,m=(4,4) if mode=='smoke' else (420,140)
    tr=rows(p/'rollouts.jsonl');dev=rows(p/'generate/responses.jsonl')
    assert all(a['prompt']==v['prompt'] and a['tokens']==v['target'] and a['id']==v['id'] for a,v in zip(tr,target[:n],strict=True))
    assert all(a['prompt']==v['prompt'] and a['id']==v['id'] for a,v in zip(dev,target[420:420+m],strict=True))
    assert read(p/'generate/config.json')['batch_size']==1
    receipt=read(p/'receipt.json')
    if mode=='formal':
        sm=rows(R/(tag+'_smoke/result/rollouts.jsonl'))
        assert all(abs(a['loss']-q['loss'])<1e-5 for a,q in zip(sm,tr[:4],strict=True))
    check=dict(updates=n//4,actual_prompts=n+m,actual_targets=n,protocol=pin['protocol'],mean_loss=mean(t['loss'] for t in tr),responses=m,
        empty=receipt['empty'],adapter=sha(p/'adapter/adapter_model.safetensors'),outputs=sha(p/'generate/responses.jsonl'))
    dump(p.parent/'checked.json',check)
    print(check,flush=True)
dump(out/'status.json',check)
