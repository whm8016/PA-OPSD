"""Recalculate short-phrase and full-phrase outcomes on identical CPU-saved predictions."""
import hashlib,sys,tarfile
from pathlib import Path
from .verify import check_probe,tokenizer,close
from .profiles import both,stats
from ..tutor_repair.task import rows,read,write,digest,add
from ..tutor_repair.measure import interval

def run(o,stage,out):
    src=o/stage
    assert (src/'exitcode').read_text().strip()=='0'
    out.mkdir()
    done=read(src/'result/done.json')
    mode='probe' if 'probe' in stage else 'full'
    assert mode==done['mode']
    cfg=done['run']
    assert cfg==read(src/'result/config.json') and cfg['updates']==cfg['api']==0 and not cfg['cuda']
    assert cfg['dtype']=='bf16' and cfg['threads']==6
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert digest(o/(stage+'.tgz'))==read(o/(stage+'.launch.json'))['hash']
    with tarfile.open(o/(stage+'.tgz')) as packet:
        for name,h in cfg['files'].items():assert hashlib.sha256(packet.extractfile(name).read()).hexdigest()==h
    assert digest(o/'cross01/admit.jsonl')==cfg['files']['admit.jsonl']
    source=o/('cpu_restore_input.json' if stage in ('cpu_probe02','cpu_probe03') else 'cpu_input.json')
    assert digest(source)==cfg['files']['input.json']
    tok=tokenizer()
    n=2 if mode=='probe' else 73
    assert done['n']==n
    items=rows(o/'cross01/admit.jsonl')[:n]
    summary={}
    table={}
    delta=[]
    for arm,m in read(source)['arms'].items():
        data=read(src/'result'/(arm+'.json'))
        assert data['verified']==392 and data['n']==n and data['sha']==m['sha']
        local=o.parent/m['path']
        if stage in ('cpu_probe02','cpu_probe03') and arm!='start':
            assert m['path']==o.name+'/fit01/result/'+arm
            local=Path(read(o/'fit01/interrupted.json')['weights'])/arm
        assert digest(local/'adapter_model.safetensors')==m['sha']
        t=[]
        for flag in [0,1]:
            seen=check_probe(src/'result'/(arm+str(flag)+'.jsonl'),items,'held',bool(flag),tok)
            for rec in seen:
                for v,x in zip(rec['ce'],[s for z in rec['nll'] for s in z],strict=True):close(sum(v)/len(v),x)
                if rec['delta'] is not None:delta.append(rec['delta'])
            if mode=='full':
                probe=rows(o/'cpu_probe01/result'/(arm+str(flag)+'.jsonl'))
                for old,new in zip(probe,seen[:2],strict=True):
                    assert {**old,'delta':None}==new
            t.append(seen)
        for scale in ['mean','total']:
            group=[dict(key=x['key'],qid=x['cur'],**both(x,y,scale)) for x,y in zip(*t,strict=True)]
            table[arm,scale]=group
            summary[arm+'_'+scale]=stats(group)
            for x in group:add(out/(arm+'_'+scale+'.jsonl'),x)
    if mode=='probe':assert len(delta)==len(read(source)['arms']) and max(delta)<.5
    if mode=='full':
        for scale in ['mean','total']:
            for k,b in [('live','fixed'),('live','start'),('fixed','start')]:
                vals=[int(x['both'])-int(y['both']) for x,y in zip(table[k,scale],table[b,scale],strict=True)]
                summary[scale+'_'+k+'-'+b]=interval(vals,[x['qid'] for x in table[k,scale]])
    write(out/'summary.json',summary)
    write(src/'verified.json',dict(ok=True,archive=digest(o/(stage+'.tar')),config=cfg,n=n,delta=delta))
    print('full vs cache',delta)
    for k,s in summary.items():
        if 'both' in s:print(k,s['both'],s['n'],s['cell'],s['right'],s['ordered'],s['direction'])
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
