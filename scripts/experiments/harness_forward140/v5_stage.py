"""Prepare manifests and validate a small real forward before full readout."""
from .v5_run import B,V,R,NEW,HERE,PORTS,CFG,PIN,REMOTE,gpu,rows,save,dump,sha,read,records,Path
from ..history_retrieval420.v5_visibility import project,parse
from collections import Counter
SRC=B/'harness_v5_visibility_20261223_r1/build01'
BASE_RESP=V/'train01_formal/result/generate/responses.jsonl'
ENTRY=HERE/'readout.py'
def stage(out,access):
    from transformers import AutoTokenizer
    from ..study_cards.content_opsd import ids
    tok=AutoTokenizer.from_pretrained('data/models/qwen2.5-7b-instruct-a09a354',local_files_only=True)
    arms=['full','first','main']
    src={a: SRC/a/'dev.jsonl' for a in arms}
    panel={a:rows(p) for a,p in src.items()}
    base=rows(BASE_RESP)
    raw=rows(NEW/'dev.jsonl')
    assert panel['full']==rows(V/'pack01/v4/dev.jsonl') and len(raw)==len(base)==140
    pin=read(R/access/'status.json')
    assert all(z['connected'] and not z['lock'] and z['adapter']==PIN for z in pin.values()) and len({z['uuid'] for z in pin.values()})==2
    cfg=dict(base='a09a35458c702b33eeacc393d103063234e8bc28',adapter=PIN,config=CFG,
        source={a:sha(p) for a,p in src.items()},script=sha(Path(__file__)),readout=sha(ENTRY),batch=1,limit=192,updates=0,greedy=True,seed=42,
        gpu=pin,baseline=sha(BASE_RESP),protocol=sha(NEW/'bundle/binding.json'))
    dump(out/'config.json',cfg)
    tests=[];allrows=[];jobs={p:[] for p in PORTS}
    for i,(orig,b) in enumerate(zip(raw,base,strict=True),1):
        seen={};triple=[]
        for a in arms:
            x=panel[a][i-1]
            assert x['id']==b['id']==orig['id'] and x['prediction']==b['prediction']==orig['prediction']
            assert x['public']==project(orig,a)['public']
            p=ids(tok,x['public'])
            if a=='full':assert p==b['prompt']
            assert len(p)+192<=32768
            row=dict(**x,i=i,arm=a,prompt=p)
            triple.append(row)
            match=seen.setdefault(tuple(p),a)
            allrows.append(dict(**row,reuse=match if match!=a else None))
            if a!='full' and match==a:jobs[PORTS[i%2]].append(row)
        if i in [1,2]:tests.extend(triple)
    save(out/'all.jsonl',allrows);save(out/'probe.jsonl',tests)
    assert len(allrows)==420 and len({x['id'] for x in allrows})==140
    for port,j in jobs.items():save(out/f'full{port}.jsonl',j)
    dump(out/'status.json',dict(n=420,work={p:len(j) for p,j in jobs.items()},hashes={p.name:sha(p) for p in out.glob('*.json*')}))
    print(read(out/'status.json'))
def launch(out,mode,pack,port,tag,probe=None):
    port=int(port);fr=R/pack
    assert mode in ('probe','full','resume') and port in PORTS
    cfg=read(fr/'config.json')
    assert cfg['adapter']==PIN and cfg['config']==CFG and cfg['readout']==sha(ENTRY) and cfg['baseline']==sha(BASE_RESP)
    stage='full' if probe else 'probe'
    inp=fr/('probe.jsonl' if not probe else f'full{port}.jsonl')
    for p in (inp,fr/'config.json'):assert sha(p)==read(fr/'status.json')['hashes'][p.name]
    uuid=cfg['gpu'][str(port)]['uuid']
    gpu.ROOT=R;gpu.FOLDER='opsd-bupt/runs/'+R.name
    gpu.device=lambda p:uuid if p==port else None
    if probe:
        check=read(R/probe/'verified.json')
        assert check['probe'] and check['uuid']==uuid and check['cfg']==sha(fr/'config.json') and check['exact']
    dump(out/'config.json',dict(stage=stage,port=port,uuid=uuid,input=sha(inp),tag=tag,source=sha(Path(__file__))))
    dest=gpu.poll(port,tag) if mode=='resume' else gpu.launch(port,tag,{'readout.py':ENTRY,'public.jsonl':inp,'config.json':fr/'config.json'},
        f'{gpu.PY} -B -u readout.py {gpu.BASE} {gpu.OLD} $HOME/{REMOTE}')
    receipt=read(dest/'stats.json');result=rows(dest/'responses.jsonl');data=rows(inp)
    assert receipt['adapter']==PIN and receipt['before']==receipt['after'] and receipt['before']['values']==20185088
    assert receipt['updates']==receipt['grad']==receipt['trainable']==0 and receipt['source']==sha(ENTRY)==sha(dest/'readout.py')
    assert receipt['n']==len(data)==len(result) and receipt['limit']==192 and receipt['batch']==1
    base=rows(BASE_RESP)
    for x,y in zip(data,result,strict=True):
        assert all(x[k]==y[k] for k in ('arm','i','id','prediction','prompt'))
        assert 0<len(y['tokens'])<=192 and y['stopped']==(y['tokens'][-1] in receipt['stops'])
        if x['arm']=='full':assert y['tokens']==base[x['i']-1]['tokens']
    dump(out/'verified.json',dict(uuid=uuid,cfg=sha(fr/'config.json'),probe=not probe,exact=True,n=len(data),receipt=receipt,hash=sha(dest/'responses.jsonl')))
