"""Move saved activation buffers to host for long sequences. Same 420 examples."""
from .live_gpu import ROOT,dump,read,sha
from pathlib import Path
import shutil,sys
out=Path(sys.argv[1])
old=ROOT/'pack02'
d=out/'full'
shutil.copytree(old/'full',d)
p=d/'runner.py'
s=p.read_text(encoding='utf8')
source='                x = op.logits(model, p, s)'
assert s.count(source)==1
s=s.replace(source,'                with torch.autograd.graph.save_on_cpu(pin_memory=True):\n    '+source)
s=s.replace('import torch\n','import os\nos.environ["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"\nimport torch\n',1)
compile(s,str(p),'exec')
p.write_text(s,encoding='utf8',newline='\n')
for v in d.iterdir():
    if v!=p:assert sha(v)==sha(old/'full'/v.name)
config=read(old/'verified.json')['full']
dump(out/'config.json',dict(parent=config['code'],change='activation offload and allocator only',script=sha(Path(__file__))))
dump(out/'verified.json',dict(full=dict(config,code=sha(p))))
