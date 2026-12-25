"""Reuse unchanged prompts and paired controls. Recompute changed dev answers only."""
from .v5_run import R,V,PORTS,HERE,REMOTE,read,rows,sha,gpu,save,dump
from .v5_stage import BASE_RESP,ENTRY
from pathlib import Path
import time,sys
from transformers import AutoTokenizer
from ..study_cards.content_opsd import ids
out=Path(sys.argv[1]);run=out.parent;src=run/'candidate02';pin=run/'pack01'
port=int(sys.argv[2]);tag=sys.argv[3]
p=src/'dev.jsonl'
assert sha(p)==read(src/'frozen.json')['dev']
cfg=read(pin/'config.json')
assert sha(pin/'config.json')==read(pin/'status.json')['hashes']['config.json']
assert cfg['baseline']==sha(BASE_RESP) and cfg['readout']==sha(ENTRY)
cfg['candidate']=sha(p)
cfg['candidate_protocol']=read(src/'config.json')['protocol']
cfg['delta_runner']=sha(Path(__file__))
dump(out/'config.json',cfg)
tokenizer=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
jobs=[];merged=[];base=rows(BASE_RESP)
all_rows=rows(pin/'all.jsonl')
for i,(x,y) in enumerate(zip(rows(p),base,strict=True),1):
    assert x['protocol']==cfg['candidate_protocol'] and x['id']==y['id']
    pt=ids(tokenizer,x['public'])
    assert x['prediction']==y['prediction'] and len(pt)+192<=32768
    if pt==y['prompt']:
        assert x['public']==all_rows[3*i-3]['public']
        merged.append(dict(**y,i=i,source='baseline'));continue
    original=all_rows[3*i-3]
    assert original['arm']=='full' and original['prompt']==y['prompt']
    jobs.append({k:v for k,v in original.items() if k!='reuse'})
    jobs.append(dict(id=x['id'],i=i,arm='candidate',public=x['public'],prediction=x['prediction'],prompt=pt))
assert len(merged)==138 and len(jobs)==4
save(out/'jobs.jsonl',jobs)
print('paired',[(x['i'],x['arm']) for x in jobs],flush=True)
uuid=cfg['gpu'][str(port)]['uuid']
gpu.ROOT=R;gpu.FOLDER='opsd-bupt/runs/'+R.name
gpu.device=lambda p:uuid if p==port else None
monitor=run/f'full01_{port}'
while not (monitor/'exit.txt').exists():time.sleep(8)
prev=read(monitor/'verified.json')
assert prev['uuid']==uuid and prev['cfg']==sha(pin/'config.json') and prev['receipt']['updates']==0
if 'resume' in sys.argv:
    result=gpu.poll(port,tag)
else:
    result=gpu.launch(port,tag,{'readout.py':ENTRY,'public.jsonl':out/'jobs.jsonl','config.json':out/'config.json'},
                      f'{gpu.PY} -B -u readout.py {gpu.BASE} {gpu.OLD} $HOME/{REMOTE}')
stats=read(result/'stats.json')
assert stats['before']==stats['after']==prev['receipt']['before'] and stats['n']==len(jobs) and stats['adapter']==cfg['adapter']
assert stats['source']==sha(ENTRY)==sha(result/'readout.py') and stats['trainable']==stats['grad']==stats['updates']==0
for x,y in zip(jobs,rows(result/'responses.jsonl'),strict=True):
    assert all(x[k]==y[k] for k in ['i','id','arm','prediction','prompt'])
    assert y['content']==tokenizer.decode(y['tokens'],skip_special_tokens=True)
    assert y['stopped']==(y['tokens'][-1] in stats['stops']) and len(y['tokens'])<=192
    if y['arm']=='full':assert y['tokens']==base[y['i']-1]['tokens']
    else:merged.append(dict(**y,source='new'))
merged.sort(key=lambda z:z['i'])
assert [t['id'] for t in merged]==[t['id'] for t in base]
save(out/'answers.jsonl',merged)
dump(out/'verified.json',dict(n=140,reused=138,new=2,controls=2,uuid=uuid,checksum=sha(out/'answers.jsonl'),raw=sha(result/'responses.jsonl'),stats=stats))
