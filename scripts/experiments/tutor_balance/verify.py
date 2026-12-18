"""Rebuild the checkpoints, refresh events, actual token labels and blind panel offline."""
import sys,hashlib,random,json
import numpy as np
from safetensors.numpy import load_file
from ..tutor_repair.task import Path,read,rows,add,write,digest,status,facts
from ..tutor_twins.source import START,TOK,Tokenizer,elements
from ..tutor_order.audit import diagnose
from .evolve import ARMS,data_key
from .policy import refresh,rank_weights
from .objective import suffix,preference

def flatten(path):
    state=load_file(str(path))
    keys=[f'base_model.model.model.layers.{j}.{name}.lora_{side}.weight' for j in range(28)
          for name in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj')
          for side in 'AB']
    assert len(state)==392 and set(state)==set(keys)
    flat=np.concatenate([state[k].ravel() for k in keys])
    assert flat.dtype==np.float32 and flat.size==20185088 and np.isfinite(flat).all()
    return flat

def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()

def check_raw(t,v,tok):
    assert all(v[k]==t[k] for k in ['i','prompt','id','prediction'])
    assert tok.decode(v['tokens'],skip_special_tokens=True)==v['content'] and 0<len(v['tokens'])<=192
    assert all(v[k]==val for k,val in status(t,v['content']).items())

def audit(o,src):
    b=o.parent;d=b/src;panel=b/'panel01'
    tok=Tokenizer.from_file(str(TOK))
    man=read(d/'done.json')
    assert man['steps']==3 and man['frozen'] and man['eval_n']==72
    assert all(digest(d/n)==h for n,h in man['sha'].items())
    cfg=read(d/'config.json')
    assert all(digest(Path(__file__).with_name(k))==h for k,h in cfg['source'].items())
    assert cfg['parent']==digest(START) and cfg['seed']==1217
    assert read(d/'locked.json')['input']==digest(panel/'manifest.json')
    assert read(d/'locked.json')['plan']==digest(b/'三轮方案.md')
    assert all(digest(panel/n)==h for n,h in read(panel/'manifest.json')['files'].items())
    ts=rows(panel/'fit.jsonl');test=rows(panel/'eval.jsonl')
    live=ts;archive={}
    for r in (1,2):
        f=d/('new'+str(r)+'.jsonl')
        bank=b/(src+'_dk'+str(r))
        assert read(bank/'bind.json')==dict(src=digest(f),tasks=digest(bank/'jobs.jsonl'),answers=digest(bank/'answers.jsonl'))
        by={v['k']:v.get('value') for v in rows(bank/'answers.jsonl')}
        jobs={v['k']:v['messages'] for v in rows(bank/'jobs.jsonl')}
        vs=rows(f)
        for t,v in zip(ts,vs,strict=True):
            check_raw(t,v,tok)
            assert json.loads(jobs[t['i']][1]['content'])==dict(context=elements(t),answer=v['content'])
        live,events=refresh(live,vs,by)
        proof=read(d/('review'+str(r)+'.json'))
        assert proof['events']==events and proof['data']==data_key(live)
        archive[r+1]=live
    o.mkdir()
    steps=rows(d/'steps.jsonl')
    assert len(steps)==15 and len({(x['arm'],x['step']) for x in steps})==15
    init=flatten(START)
    initial=sha(init)
    first=steps[0]['info']
    assert all(v['parent']==initial for v in steps if v['step']==1)
    states={'parent':initial};ids=[x['i'] for x in ts]
    used=rows(d/'used.jsonl')
    logs=rows(d/'tokens.jsonl');grads=rows(d/'grads.jsonl')
    assert len(used)==len(grads)==len(logs)//2
    for j,(u,g) in enumerate(zip(used,grads,strict=True)):
        tset=archive[u['step']] if u['step']>1 and 'live' in u['group'] else ts
        ix=ids.index(u['i']);t=tset[ix]
        assert all(t[k]==u[k] for k in ('i','chosen','rejected','prefix','src'))
        info=next(x['info'] for x in steps if x['step']==u['step'] and x['group']==u['group'])
        ref=info['ref'][str(t['i'])]
        assert g['i']==u['i'] and g['grad']>0 and g['nonzero']==392 and ref==g['ref']
        assert abs(info['gaps'][ix]-g['margin'])<2e-4
        loss,scale=preference(info['gaps'][ix],ref)
        assert loss==g['loss'] and scale==g['scale']
        for z,k in enumerate(('chosen','rejected')):
            l=logs[j*2+z]
            _,cut,y=suffix(t,k)
            assert l['cut']==cut and l['key']==k and l['labels']==y and l['scale']==scale*(-1)**z
            assert min(l['first'],l['last'])>0
            assert tok.decode(t[k],skip_special_tokens=True)==t['texts'][z]
    for name in ARMS:
        last=init
        for r in (1,2,3):
            x,=[v for v in steps if v['step']==r and v['arm']==name]
            assert x['parent']==sha(last)
            ts1=archive[r] if name=='live' and r>1 else ts
            assert x['data']==data_key(ts1)
            assert [v['i'] for v in used if v['step']==r and name in v['group']]==ids
            assert x['tokens']==sum(len(t['chosen'])+len(t['rejected'])-2*t['prefix'] for t in ts1)
            w,_,_=rank_weights(ts1,x['info']['cos'])
            want={'fixed':first['weights'],'shuffle':first['shift'],'uniform':[.125]*8}.get(name,w)
            assert x['weights']==want and all(abs(sum(v for v,t in zip(want,ts1) if t['kind']==kind)-.5)<1e-8 for kind in 'HM')
            f=d/(name+str(r))/'adapter_model.safetensors'
            assert x['checkpoint']==digest(f)
            target=flatten(f)
            assert x['result']==sha(target)
            diff=target-last;length=float(np.linalg.norm(diff.astype(np.float64)))
            assert abs(length-.02)<1e-6 and abs(length-x['change'])<1e-8 and x['changed']==np.count_nonzero(diff)
            add(o/'verified.jsonl',dict(name=name,step=r,length=length,tokens=x['tokens'],from_start=x['from_start'],weights=want))
            last=target
        states[name]=sha(last)
    assert read(d/'trained.json')['weights']=={k:states[k] for k in ARMS}
    blind={};links=[]
    for a in rows(d/'eval.jsonl'):
        arm=a['name']
        assert a['state']==states[arm] and a['sha']==digest(d/(arm+'.jsonl'))
        if a['reused']:assert states[a['reused']]==states[arm]
        for t,v in zip(test,rows(d/(arm+'.jsonl')),strict=True):
            check_raw(t,v,tok)
            key=hashlib.sha256((t['id']+'|'+v['content']).encode()).hexdigest()
            blind[key]=dict(key=key,i=t['i'],q=facts(t)[0],text=v['content'])
            links.append(dict(key=key,i=t['i'],name=arm,n=len(v['tokens']),limit=len(v['tokens'])==192,outside=v['outside']))
    assert len(links)==len(set((x['i'],x['name']) for x in links))==72
    records=list(blind.values());random.Random(1217).shuffle(records)
    for j,t in enumerate(records,1):t['j']=j;add(o/'blind.jsonl',t)
    for x in links:add(o/'links.jsonl',dict(**x,j=blind[x['key']]['j']))
    for t in test:add(o/'people.jsonl',t)
    diagnose(o,test)
    info=dict(passed=True,n=len(links),unique=len(records),blind=digest(o/'blind.jsonl'),links=digest(o/'links.jsonl'),
              people=digest(o/'people.jsonl'),training=digest(o/'verified.jsonl'),roles=states)
    write(o/'passed.json',info);print(info)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
