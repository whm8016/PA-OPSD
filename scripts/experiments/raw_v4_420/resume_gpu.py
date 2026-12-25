"""Frozen replica of the training-time single-example readout. No optimizer."""
from pathlib import Path
import json,sys,torch,time
from evaluate import init,sha,fingerprint,append,data
from train import generate
base,old,adapter=map(Path,sys.argv[1:])
cfg=json.loads(Path('config.json').read_text())
assert cfg['operation']=='read_only' and cfg['trainer']==sha(Path('train.py'))
assert cfg['inputs']==sha(Path('dev.jsonl')) and cfg['entry']==sha(Path(__file__))
assert not Path('train.jsonl').exists() and not Path('check.jsonl').exists()
dev=data.read_jsonl(Path('dev.jsonl'))
assert len(dev)==cfg['n'] and all(set(x)=={'id','prediction','prompt','public'} for x in dev)
torch.use_deterministic_algorithms(True)
net,tok=init(cfg,base,old,adapter,False)
assert not any(p.requires_grad for p in net.parameters())
before=fingerprint(net)
assert before==cfg['fingerprint']
out=Path('result')
out.mkdir()
start=time.time()
generate(net,tok,out,dev)
assert fingerprint(net)==before and all(p.grad is None for p in net.parameters())
append(out/'receipt.json',dict(updates=0,frozen=True,pin=cfg['pin'],fingerprint=before,n=len(dev),elapsed=time.time()-start))
