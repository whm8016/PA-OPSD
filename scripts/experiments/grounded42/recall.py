"""A public-only paired readout of explicitly recorded outcomes. No model updates."""
from collections import Counter
import math,re,sys,time,json,shutil
from . import (R,J,SRC,G,DEVICES,JS,PRE,START,CFG,TEACHER,read,rows,sha,dump,lines,
               inputs,card,qid,hidden)
from ..dk_teacher128.remote import connect,parent
from ..tutor_harness20.design import ids,encode
from .judge import job

PROTOCOL=R/'正误读取约定.md'
S=R/'lookup02'
FORM={
    'say':('你在[{}]这道题上答','对','错'),
    'record':('你做过的[{}]这道题，当时的记录是','正确','错误')}
ORDER=('start','a','b','rawce','clean','cleance','math','state','evolve','trim','process')

def id_of(h):return h.splitlines()[0].strip('[]')

def select(records,now):
    n=Counter(map(id_of,records))
    eligible=[];pair=[]
    for i,h in enumerate(records):
        if n[id_of(h)]==1 and id_of(h)!=now:
            assert h.endswith(('结果: 正确','结果: 错误'))
            eligible.append(i)
    for answer in ('正确','错误'):
        found=next((i for i in eligible if records[i].endswith(answer)),None)
        if found is not None:pair.append(found)
    return eligible,pair if len(pair)==2 else []

def flip(msg,source,pair):
    assert len(pair)==2
    a,b=pair
    view=source['可引用历史'].copy()
    assert view[a].endswith('结果: 正确') and view[b].endswith('结果: 错误')
    view[a]=view[a][:-2]+'错误'
    view[b]=view[b][:-2]+'正确'
    alt={**source,'可引用历史':view}
    old,new=(json.dumps(v,ensure_ascii=False) for v in (source,alt))
    assert msg[-1]['content'].count(old)==1
    swapped=[*msg[:-1],dict(msg[-1],content=msg[-1]['content'].replace(old,new))]
    t1,t2=encode(msg),encode(swapped)
    assert len(t1)==len(t2) and t1!=t2
    changed=[(x,y) for x,y in zip(t1,t2) if x!=y]
    left,right=ids(' 正确'),ids(' 错误')
    assert len(left)==len(right)==3
    assert Counter(changed)==Counter(zip(left+right,right+left))
    return swapped

def prepare():
    _,_,dev=inputs();base=rows(J/'baseline.jsonl')
    all_rows=[];targets=[]
    for i,(x,v) in enumerate(zip(dev,base,strict=True),1):
        source=card(x);history=source['可引用历史'];now=qid(x)
        assert v['id']==x['id'] and encode(x['public'])==v['prompt']
        considered,pair=select(history,now)
        inputs_by={'real':x['public']}
        if pair:inputs_by['flip']=flip(x['public'],source,pair)
        prompts={k:encode(msg) for k,msg in inputs_by.items()}
        tasks=[]; labels=[]
        for s,jj in [('real',considered),('flip',pair)]:
            for j in jj:
                h=history[j]
                old=id_of(h)
                sign=1 if h.endswith('正确') else -1
                for mode,(frame,yes,no) in FORM.items():
                    prefix=frame.format(old)
                    assert all(len(ids(t))==1 and ids(prefix+t)==ids(prefix)+ids(t) for t in (yes,no))
                    words=[ids(t)[0] for t in (yes,no)]
                    tasks.append(dict(s=s,mode=mode,j=j,old=old,lead=prefix,prefix=ids(prefix),candidates=words))
                    labels.append(dict(s=s,j=j,mode=mode,old=old,paired=j in pair,target=sign if s=='real' else -sign))
        all_rows.append(dict(i=i,prompts=inputs_by,encoded=prompts,tasks=tasks))
        targets.append(dict(i=i,q=now,n=len(history),used=considered,pair=pair,truth=labels))
    n=sum(t['n'] for t in targets);f=sum(len(t['used']) for t in targets);p=sum(bool(t['pair']) for t in targets)
    total=sum(len(x['tasks']) for x in all_rows)
    assert (n,f,p,total)==(364,360,110,1160)
    assert sum(not v['used'] for v in targets)==4
    S.mkdir(exist_ok=True)
    for k,d in [('inputs',all_rows),('labels',targets)]:
        path=S/(k+'.jsonl')
        if not path.exists():lines(path,d)
        assert rows(path)==d
    manifest=dict(protocol=sha(PROTOCOL),dev=sha(J/'dev.jsonl'),original=sha(J/'baseline.jsonl'),
        inputs=sha(S/'inputs.jsonl'),labels=sha(S/'labels.jsonl'),n=n,kept=f,pairs=p,total=total,forward=140,
        source=sha(SRC/'recall.py'),gpu=sha(SRC/'recall_gpu.py'),train=0,api=0)
    if not (S/'plan.json').exists():dump(S/'plan.json',manifest)
    assert read(S/'plan.json')==manifest
    previous=read(R/'lookup01/plan.json')
    assert dict(manifest,source=previous['source'])==previous
    assert all(sha(R/'lookup01'/(k+'.jsonl'))==manifest[k] for k in ('inputs','labels'))
    print('locked',n,f,p,total)
    return all_rows

def checkpoints(arms):
    assert set(arms)<=set(ORDER) and len(arms)==len(set(arms)) and arms[0]=='start'
    assert not {'process','evolve'}<=set(arms)
    cfg={}
    for arm in arms:
        if arm=='start':
            folder=G/'uniform/adapter'
            remote='opsd-bupt/runs/'+G.name+'/uniform/adapter'
            expected=START
        else:
            t=J/(arm+'02') if arm in ('a','b') else job(arm)
            folder=t/'result/adapter'
            r=read(t/'verified.json')
            assert r['start']==START and r['teacher']==TEACHER and r['n']==140 and r['steps']==32
            assert sha(t/'result/responses.jsonl')==r['sha']
            remote=read(t/'launched.json')['remote']+'/result/adapter'
            expected=r['student']
            assert read(t/'returned.json')['files']['result/adapter/adapter_model.safetensors']==expected
        assert re.fullmatch(r'opsd-bupt/runs/[a-z0-9_/]+/adapter',remote)
        assert sha(folder/'adapter_model.safetensors')==expected
        config=sha(folder/'adapter_config.json')
        if arm=='start':assert config==CFG
        cfg[arm]=dict(remote=remote,weights=expected,config=config)
    assert len({v['weights'] for v in cfg.values()})==len(arms)
    return cfg

def package(j,pilot,arms):
    source=prepare();versions=checkpoints(arms)
    p=j/'payload';p.mkdir(parents=True)
    assert sha(JS/'gpu.py')==read(R/'plan.json')['components']['gpu.py']
    boot=(JS/'gpu.py').read_text('utf8').split('@torch.inference_mode()')[0]
    assert 'def audit(before)' in boot and 'set_peft_model_state_dict' in boot and 'opt.step' not in boot
    (p/'boot.py').write_bytes(boot.replace('\nimport learn\n','\n').encode())
    assert sha(PRE/'code.zip')==read(R/'plan.json')['components']['code.zip']
    for f in (PRE/'code.zip',SRC/'recall_gpu.py'):shutil.copyfile(f,p/f.name)
    for f in p.glob('*.py'):compile(f.read_text('utf8'),str(f),'exec')
    lines(p/'public.jsonl',source[:4] if pilot else source)
    cfg=dict(seed=42,start=START,teacher=TEACHER,config=CFG,uuid=DEVICES[21592],smoke=pilot,versions=versions,
              lock=sha(S/'plan.json'),sha={f.name:sha(f) for f in p.iterdir()})
    dump(p/'bind.json',cfg)
    return cfg

def verify(j):
    from safetensors import safe_open
    import torch
    torch.set_num_threads(1)
    p=j/'payload';d=j/'result'
    cfg=read(p/'bind.json');arms=list(cfg['versions'])
    pilot=cfg['smoke'];n=4 if pilot else 140
    assert cfg['uuid']==DEVICES[21592] and cfg['lock']==sha(S/'plan.json')
    assert cfg['versions']==checkpoints(arms)
    assert all(sha(p/k)==v for k,v in cfg['sha'].items())
    assert cfg['sha']['recall_gpu.py']==sha(SRC/'recall_gpu.py')==read(S/'plan.json')['gpu']
    r=read(j/'returned.json');assert r['exit']==0 and sha(j/'return.tar')==r['archive']
    assert all(sha(j/f)==h for f,h in r['files'].items())
    samples=rows(p/'public.jsonl');assert samples==prepare()[:n]
    done=read(d/'done.json')
    assert done['versions']==cfg['versions'] and done['n']==n and done['gradients']==done['updates']==0
    assert done['frozen'] and done['teacher']==TEACHER and done['deterministic']
    keys=set();tot=0;files={};err=0.;gap=0.
    with safe_open(d/'anchor.safetensors',framework='pt',device='cpu') as fp:
        stored_keys=set(fp.keys())
        for arm in arms:
            output=d/(arm+'.jsonl');records=rows(output)
            assert len(records)==n
            files[arm]=sha(output)
            for x,y in zip(samples,records,strict=True):
                assert y['i']==x['i'] and y['weights']==cfg['versions'][arm]['weights']
                for ix,(t,u) in enumerate(zip(x['tasks'],y['scores'],strict=True)):
                    ps=x['encoded'][t['s']]+t['prefix']
                    assert u['index']==len(ps)-1 and u['candidates']==t['candidates'] and u['j']==t['j'] and u['s']==t['s'] and u['mode']==t['mode']
                    assert all(math.isfinite(v) for v in u['logit']+[u['logz']])
                    assert sum(math.exp(v-u['logz']) for v in u['logit'])<1.00001
                    tot+=1
                    if x['i']<=4 and ix==0:
                        k=f"{arm}_{x['i']}";keys.add(k)
                        g=fp.get_tensor(k).double()
                        assert len(g)==152064 and torch.isfinite(g).all()
                        assert g[u['candidates']].tolist()==u['logit']
                        err=max(err,abs(g.logsumexp(0).item()-u['logz']))
                        gap=max(gap,u['singleton_delta'])
            if not pilot:
                sm=R/j.name.replace('_fit','_smoke')
                assert rows(sm/'result'/(arm+'.jsonl'))==records[:4]
    assert stored_keys==keys and len(keys)==4*len(arms) and err<1e-4 and done['rows']==tot
    meta=dict(arms=arms,n=n,public_with_history=sum(bool(v['tasks']) for v in samples),train=0,api=0,updates=0,rows=tot,
             student_weights=cfg['versions'],elapsed=done['seconds'],maxerr=err,singleton_delta=gap,full_vocab=len(keys),
             hashes=files,source=cfg['lock'],first_replayed=not pilot,anchor=sha(d/'anchor.safetensors'))
    if not (j/'verified.json').exists():dump(j/'verified.json',meta)
    assert read(j/'verified.json')==meta
    print('outcome check',n,tot,err,gap)

def run(name,arms):
    hidden()
    assert re.fullmatch(r'recall_(smoke|fit)\d\d',name)
    sm='_smoke'in name;j=R/name
    cfg=package(j,sm,arms) if not j.exists() else read(j/'payload/bind.json')
    assert cfg['versions']==checkpoints(arms) and cfg['smoke']==sm and cfg['lock']==sha(S/'plan.json')
    if not sm:
        pilot=R/name.replace('_fit','_smoke')
        a=read(pilot/'payload/bind.json')
        assert read(pilot/'verified.json')['n']==4 and a['versions']==cfg['versions'] and a['lock']==cfg['lock']
        for f in ('code.zip','boot.py','recall_gpu.py'):assert a['sha'][f]==cfg['sha'][f]
    for f,h in cfg['sha'].items():assert sha(j/'payload'/f)==h
    ctl=connect(R,21592,DEVICES[21592]);s=ctl.ship
    cmd=f'flock -n -E 96 "$HOME/opsd-bupt/experiment-{DEVICES[21592]}.lock" {s.PY} -B -u recall_gpu.py {s.MODEL} {parent} {ctl.adapter}'
    if not (j/'launched.json').exists():
        while ctl.queue():
            print('queue busy',time.time());time.sleep(24)
        s.launch(j,j/'payload',cmd,7200)
    x=read(j/'launched.json')
    assert x['remote']==s.WHERE+'/'+name and x['command']==cmd and x['sha']==sha(j/'send.tgz')
    if not (j/'returned.json').exists():s.collect(j,x['remote'],7200)
    verify(j)
if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='prepare':prepare()
    elif cmd=='verify':
        for arg in args:verify(R/arg)
    elif cmd=='run':
        pilot,full,*arms=args
        run(pilot,arms)
        run(full,arms)
    else:raise ValueError(cmd)
