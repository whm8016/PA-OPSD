"""Launch isolated paired runs. No grading inputs, no training, no auto-release."""
from .common import *
import ctypes,sys
from ..history_retrieval420 import live_gpu as gpu
out=Path(sys.argv[1])
stage=sys.argv[2];port=int(sys.argv[3]);tag=sys.argv[4]
assert not ctypes.windll.kernel32.GetConsoleWindow()
assert stage in ['probe','full'] and port in PORTS
fr=ROOT/'freeze01'
pin=read(ROOT/'access01/status.json')[str(port)]
assert pin['connected'] and pin['device']==gpu.device(port)
gpu.ROOT=ROOT;gpu.FOLDER='opsd-bupt/runs/'+ROOT.name
gpu.device=lambda k:pin['device'] if k==port else None
input_file=fr/f'{stage}{port}.jsonl'
h=read(fr/'status.json')['hashes']
for src in [input_file,fr/'config.json']:assert sha(src)==h[src.name]
if stage=='full':
    input_file=ROOT/'admit01/paired.jsonl'
    assert port==21647 and sha(input_file)==read(ROOT/'admit01/status.json')['paired']
    assert read(ROOT/'admit01/status.json')['admitted'] and read(ROOT/'admit01/status.json')['code']==sha(HERE/'readout.py')
remote='$HOME/opsd-bupt/runs/'+LIVE.name+'/train02_retain_formal/result/adapter'
name=tag+'_'+str(port)
dump(out/'config.json',dict(port=port,dir=name,stage=stage,manifest=sha(input_file),source=sha(Path(__file__)),uuid=pin['device']))
if len(sys.argv)>5 and sys.argv[5]=='resume':
    dest=gpu.poll(port,name)
else:
    dest=gpu.launch(port,name,{'readout.py':HERE/'readout.py','public.jsonl':input_file,'config.json':fr/'config.json'},
        f'{gpu.PY} -B -u readout.py {gpu.BASE} {gpu.OLD} {remote}')
stats=read(dest/'stats.json')
assert stats['before']==stats['after'] and stats['adapter']==PIN and stats['source']==sha(HERE/'readout.py')==sha(dest/'readout.py')
assert stats['updates']==stats['trainable']==stats['grad']==0
v=rows(dest/'responses.jsonl')
assert len(v)==stats['n']==(6 if stage=='probe' else 280)
for x,y in zip(rows(input_file),v,strict=True):
    assert all(x[k]==y[k] for k in ('id','arm','i','prediction','prompt'))
    assert 0<len(y['tokens'])<=192 and bool(y['tokens'][-1] in stats['stops'])==y['stopped']
dump(out/'verified.json',dict(n=len(v),receipt=stats,empty=sum(not x['content'].strip() for x in v),hash=sha(dest/'responses.jsonl')))
