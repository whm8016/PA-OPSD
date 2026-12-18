"""Three actual updates per branch. Identical states and identical corpora share a derivative."""
from .engine import Engine,read,rows,write,digest,add,Path
from .smoke import dataset
from .policy import rank_weights,refresh
from .influence import sig
from ..tutor_repair.task import status
import sys,os,subprocess as sp,hashlib,json
ARMS=['uniform','fixed','shuffle','rank','live']

def data_key(ts):
    return hashlib.sha256(json.dumps([[t['i'],t['chosen'],t['rejected']] for t in ts]).encode()).hexdigest()

def save(net,d,x):
    import torch
    from safetensors.torch import load_file
    net.put(x)
    net.net.save_pretrained(d,safe_serialization=True,save_embedding_layers=False)
    path=d/'adapter_model.safetensors'
    state=load_file(str(path))
    assert len(state)==392 and all(torch.equal(p.detach().cpu(),state.pop(k.replace('.default.','.'))) for k,p in net.params.items())
    return digest(path)

def rollout(net,o,ts,name):
    for j in range(0,len(ts),2):net.generate(ts[j:j+2],name)
    vs=rows(o/(name+'.jsonl'))
    assert len(vs)==len(ts)
    for t,v in zip(ts,vs):
        assert all(t[k]==v[k] for k in ['i','id','prediction','prompt'])
        assert net.tok.decode(v['tokens'],skip_special_tokens=True)==v['content']
        assert all(v[k]==u for k,u in status(t,v['content']).items())
    return vs

def feedback(o,ts,vs,r,py):
    f=o/('new'+str(r)+'.jsonl')
    base=o.parent/(o.name+'_dk'+str(r))
    with open(str(base)+'.worker.log','x',encoding='utf8') as h:
        cmd=[py,'-B','-X','utf8','-u','-m',__package__+'.feedback',str(base),str(f)]
        proc=sp.run(cmd,stdout=h,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW)
    assert proc.returncode==0
    bind=read(base/'bind.json')
    assert bind['src']==digest(f) and bind['answers']==read(base/'done.json')['sha']==digest(base/'answers.jsonl')
    feedback={v['k']:v.get('value') for v in rows(base/'answers.jsonl')}
    ts,events=refresh(ts,vs,feedback)
    write(o/('review'+str(r)+'.json'),dict(events=events,labels=feedback,sha=bind['answers'],data=data_key(ts)))
    print('feedback',r,[e['i'] for e in events if e['use']],flush=True)
    return ts

def unit_derivatives(net,ts,state,r,name,ref):
    import torch
    net.put(state)
    gs=[];gaps=[]
    for t in ts:
        at=net.gap(t,f'{r}_{name}')
        g=net.gradient(t,at,ref[t['i']])
        gs.append(g/g.double().norm().item());gaps.append(at)
    assert net.frozen() and torch.equal(net.flat(),state)
    # Double precision Gram by chunks, avoid an extra full double matrix.
    cross=torch.zeros((len(ts),len(ts)),dtype=torch.float64)
    for j in range(0,len(gs[0]),250000):
        sl=torch.stack([u[j:j+250000] for u in gs]).double()
        cross+=sl@sl.T
    assert torch.allclose(cross.diag(),torch.ones(len(ts),dtype=torch.double),atol=1e-6)
    weights,shift,scores=rank_weights(ts,cross.tolist())
    return gs,dict(weights=weights,shift=shift,scores=scores,gaps=gaps,ref=ref,cos=cross.tolist())

def advance(state,gs,weights):
    import torch
    assert abs(sum(weights)-1)<1e-7
    direction=torch.zeros_like(state)
    for g,w in zip(gs,weights,strict=True):direction.add_(g,alpha=w)
    norm=direction.double().norm().item()
    assert norm>0
    new=state-(.02/norm)*direction
    change=(new-state).double().norm().item()
    assert abs(change-.02)<1e-6
    return new,dict(norm=norm,lr=.02/norm,change=change,changed=torch.count_nonzero(new-state).item())

def run(o,py):
    import torch
    b=o.parent;panel=b/'panel01'
    gate=read(b/'score01/summary.json')
    assert gate['gate'] and gate['sha']==digest(b/'score01/all.jsonl')
    man=read(panel/'manifest.json')
    assert man['gate']==digest(b/'score01/summary.json') and man['plan']==digest(b/'三轮方案.md')
    assert all(digest(panel/k)==v for k,v in man['files'].items())
    fit=rows(panel/'fit.jsonl');test=rows(panel/'eval.jsonl')
    assert fit==dataset(b,'inputs01') and len(fit)==8 and len(test)==12
    assert read(b/'check02/passed.json')['source']==digest(b/'smoke02/done.json')
    assert all(digest(Path(__file__).with_name(k))==read(b/'smoke02/config.json')['source'][k] for k in ['engine.py','objective.py','smoke.py','source.py'])
    o.mkdir()
    write(o/'locked.json',dict(input=digest(panel/'manifest.json'),plan=man['plan'],steps=3,bs=2,max_tokens=192,arms=ARMS,unit=.02,seed=1217))
    net=Engine(o,fit+test)
    refs={t['i']:net.gap(t,'frozen') for t in fit}
    assert list(refs.values())==read(b/'influence01/zero.json')['ref']
    current=fit;live_ref=refs.copy()
    states={k:net.start for k in ARMS}
    for r in [1,2,3]:
        pools={k:(current if k=='live' else fit) for k in ARMS}
        groups={}
        for name in ARMS:
            key=(sig(states[name]),data_key(pools[name]))
            groups.setdefault(key,[]).append(name)
        nxt={}
        for (sha,tag),names in groups.items():
            first=names[0];ts=pools[first];state=states[first]
            for t in ts:add(o/'used.jsonl',dict(step=r,group=names,i=t['i'],src=t['src'],prefix=t['prefix'],
                                               chosen=t['chosen'],rejected=t['rejected']))
            gs,info=unit_derivatives(net,ts,state,r,first,live_ref if first=='live' else refs)
            if r==1:
                assert len(groups)==1
                initial=info['weights'];rotated=info['shift']
            for name in names:
                w={'uniform':[.125]*8,'fixed':initial,'shuffle':rotated,'rank':info['weights'],'live':info['weights']}[name]
                updated,changes=advance(state,gs,w)
                nxt[name]=updated
                checkpoint=save(net,o/(name+str(r)),updated)
                add(o/'steps.jsonl',dict(arm=name,step=r,parent=sha,data=tag,group=names,weights=w,info=info,
                    result=sig(updated),checkpoint=checkpoint,tokens=sum(len(t['chosen'])+len(t['rejected'])-2*t['prefix'] for t in ts),
                    from_start=float((updated-net.start).double().norm()),**changes))
                print('updated',r,name,w,checkpoint[:12],flush=True)
            del gs
        states=nxt
        if r<3:
            net.put(states['live'])
            vs=rollout(net,o,current,'new'+str(r))
            revised=feedback(o,current,vs,r,py)
            net.put(net.start)
            for u,t in zip(revised,current,strict=True):
                if u['rejected']!=t['rejected']:
                    assert net.tok.decode(u['rejected'],skip_special_tokens=True)==u['texts'][1]
                    live_ref[u['i']]=net.gap(u,'reference_new_'+str(r))
            current=revised
    assert net.frozen()
    write(o/'trained.json',dict(steps=digest(o/'steps.jsonl'),labels=digest(o/'used.jsonl'),weights={k:sig(x) for k,x in states.items()}))
    seen={}
    for name,state in [('parent',net.start),*states.items()]:
        sha=sig(state)
        if sha in seen:
            for v in rows(o/(seen[sha]+'.jsonl')):add(o/(name+'.jsonl'),v)
        else:
            net.put(state);rollout(net,o,test,name)
            assert torch.equal(net.flat(),state) and net.frozen()
        add(o/'eval.jsonl',dict(name=name,state=sha,reused=seen.get(sha),sha=digest(o/(name+'.jsonl'))))
        seen[sha]=name
    write(o/'done.json',dict(branches=5,steps=3,frozen=True,eval_n=72,peak=torch.cuda.max_memory_allocated(),
            sha={f.name:digest(f) for f in o.iterdir() if f.is_file()}))

if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
