"""Check the true batch sizes, exact replay, and offline diagnosis on every returned item."""
from .panel import *
from ..harness.novelty.pack import BASE as LABELS
import re
def run(out,stage):
    out.mkdir()
    s=BASE/stage
    smoke=stage.startswith('smoke')
    o=s/'result'
    receipt=read(s/'returned.json')
    assert receipt['sha']==digest(s/'return.tar') and receipt['rc']=='0'
    done=checked(o)
    cfg=read(o/'config.json')
    panel=BASE/'panel01'
    m=read(panel/'manifest.json')
    assert m['code']==digest(Path(__file__).with_name('panel.py'))
    assert done['inputs']==cfg['input']==digest(panel/'manifest.json')
    assert m['files']=={'dev.jsonl':digest(panel/'dev.jsonl')}
    assert m['refs']=={k:digest(f) for k,f in RAW.items()}
    assert done['entry']==digest(Path(__file__).with_name('cross.py'))
    assert done['steps']==done['api']==cfg['lr']==cfg['prefix']==0
    assert done['weights']==[INIT,FINAL] and cfg['parent']==INIT
    assert cfg['code'][0]==digest(s/'engine.py') and cfg['plan']==m['plan']==digest(BASE/'预案.md')
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28' and cfg['seed']==1216
    assert cfg['dev']==(16 if smoke else 140) and (cfg['replay_batch'],cfg['generation_batch'])==(4,16)
    log=(s/'run.log').read_text('utf8')
    dev=rows(panel/'dev.jsonl')[:cfg['dev']]
    t=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    replay={}
    if not smoke:
        prev=read(BASE/'audit_smoke01/verified.json')
        prior=BASE/prev['stage']/'result'
        assert prev['ok'] and prev['done']==digest(prior/'done.json') and checked(prior)['entry']==done['entry']
    for arm in ('u','t'):
        if smoke:
            old=rows(RAW[arm+'4'])[:4]
            trial=rows(o/(arm+'4.jsonl'))
            assert arm+'4 4 4 ' in log
            for x,y,z in zip(dev[:4],old,trial,strict=True):
                verify(t,x,z)
                assert y['tokens']==z['tokens']
            replay[arm+'4']=len(trial)
        got=rows(o/(arm+'16.jsonl'))
        calls=[(int(i),int(n)) for i,n in re.findall(arm+r'16 (\d+) (\d+) ',log)]
        assert calls==[(min(i+16,len(dev)),len(dev)) for i in range(0,len(dev),16)]
        for x,y in zip(dev,got,strict=True):
            verify(t,x,y)
            add(out/(arm+'.jsonl'),dict(id=x['id'],q=x['q'],cap=len(y['tokens'])==192,
                empty=not y['content'],**status(x,y['content'])))
        if arm=='u':replay['archived']=sum(y['tokens']==z['tokens'] for y,z in zip(got,rows(RAW['archived'])))
        if not smoke:
            assert got[:16]==rows(prior/(arm+'16.jsonl'))
            replay[arm+'16']=16
    gold={x['id']:x['gold'] for x in rows(LABELS/'eval02/paired.jsonl')}
    labels=sorted(set(gold.values()))
    assert len(labels)==4 and len(gold)==280
    matrix=[[0]*4 for _ in labels]
    for x in dev:
        key=x['id'];pred=x['prediction']
        matrix[labels.index(gold[key])][labels.index(pred)]+=1
        add(out/'diagnose.jsonl',dict(id=key,prediction=pred,gold=gold[key]))
    n=[sum(g) for g in matrix]
    tp=[row[i] for i,row in enumerate(matrix)]
    f=[2*k/max(1,n[j]+sum(v[j] for v in matrix)) for j,k in enumerate(tp)]
    diag=dict(labels=labels,matrix=matrix,n=n,correct=sum(tp),recall=[v/k if k else None for v,k in zip(tp,n)],macro=sum(f)/4)
    print(diag,replay)
    write(out/'verified.json',dict(ok=True,stage=stage,api=0,steps=0,diag=diag,replay=replay,
        done=digest(o/'done.json'),code=done['entry'],panel=done['inputs'],audit=digest(__file__)))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
