"""Supplemental branch after verifying one missed mixed negative. No editing of raw responses."""
from .evolve import (Engine,read,write,rows,add,Path,digest,refresh,rollout,feedback,
                     unit_derivatives,advance,save,sig,dataset,data_key)
import sys,os,ctypes,subprocess as sp

def load_adapter(d):
    import torch
    from safetensors.torch import load_file
    st=load_file(str(d/'adapter_model.safetensors'))
    keys=[f'base_model.model.model.layers.{j}.{m}.lora_{k}.weight' for j in range(28)
        for m in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj') for k in 'AB']
    assert len(st)==392 and set(keys)==set(st)
    return torch.cat([st[k].flatten() for k in keys])

def selected(ts,d,r,veto):
    info=read(d/f'review{r}.json')
    raw=rows(d/f'new{r}.jsonl')
    labels={int(k):v for k,v in info['labels'].items()}
    before,events=refresh(ts,raw,labels)
    assert events==info['events'] and data_key(before)==info['data']
    assert set(veto)<={e['i'] for e in events if e['use']}
    return [x if x['i'] in veto else y for x,y in zip(ts,before,strict=True)]

def run(o,r,py):
    import torch
    o.mkdir()
    root=o.parent;main=root/'fit01'
    assert read(main/'done.json')['frozen'] and digest(main/'steps.jsonl')==read(main/'trained.json')['steps']
    cfg=read(main/'config.json')
    assert all(digest(Path(__file__).with_name(k))==v for k,v in cfg['source'].items())
    panel=root/'panel01'
    assert all(digest(panel/k)==v for k,v in read(panel/'manifest.json')['files'].items())
    fit=dataset(root,'inputs01')
    assert fit==rows(panel/'fit.jsonl')
    test=rows(panel/'eval.jsonl')
    ts=selected(fit,main,1,[314])
    assert [v['i'] for v in ts if v['src'][1]=='current']==[2,225,378]
    if r==2:
        parent=main/'live1'
        proof=next(u for u in rows(main/'steps.jsonl') if u['arm']=='live' and u['step']==1)
    else:
        assert r==3
        d=root/'correct02'
        ok=read(root/'补充复核.json')
        assert ok['raw']==digest(d/'new2.jsonl') and ok['labels']==digest(d/'review2.json')
        ts=selected(ts,d,2,[int(i) for i in ok['veto']])
        proof=read(d/'step.json')
        parent=d/'live2'
    assert digest(parent/'adapter_model.safetensors')==proof['checkpoint']
    state=load_adapter(parent)
    assert sig(state)==proof['result']
    for t in ts:add(o/'used.jsonl',t)
    write(o/'batch.json',dict(r=r,plan=digest(root/'混合错误补充.md'),parent=sig(state),data=data_key(ts)))
    net=Engine(o,ts+test)
    refs={t['i']:net.gap(t,'reference') for t in ts}
    gs,info=unit_derivatives(net,ts,state,r,'corrected',refs)
    new,change=advance(state,gs,info['weights'])
    del gs
    checkpoint=save(net,o/f'live{r}',new)
    write(o/'step.json',dict(step=r,checkpoint=checkpoint,parent=sig(state),result=sig(new),
          tokens=sum(len(t['chosen'])+len(t['rejected'])-2*t['prefix'] for t in ts),from_start=float((new-net.start).double().norm()),info=info,**change))
    print('verified',r,checkpoint,info['weights'],flush=True)
    if r==2:
        vs=rollout(net,o,ts,'new2')
        feedback(o,ts,vs,2,py)
    else:rollout(net,o,test,'corrected')
    assert net.frozen() and torch.equal(net.flat(),new)
    write(o/'done.json',dict(frozen=True,steps=1,sha={f.name:digest(f) for f in o.iterdir() if f.is_file()}))

if __name__=='__main__':
    if sys.argv[1]=='hidden':
        with open(sys.argv[2]+'.worker.log','x',encoding='utf8') as h:
            env=dict(os.environ,PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            sys.exit(sp.run([sys.executable,'-B','-X','utf8=0','-u','-m',__spec__.name,*sys.argv[2:]],env=env,stdout=h,stderr=sp.STDOUT,creationflags=sp.CREATE_NO_WINDOW).returncode)
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    out=Path(sys.argv[1])
    if len(sys.argv)>4 and not (out.parent/'fit01/done.json').is_file():
        kernel=ctypes.windll.kernel32
        kernel.OpenProcess.restype=ctypes.c_void_p
        handle=kernel.OpenProcess(0x100000,False,int(sys.argv[4]))
        assert handle
        print('waiting on',sys.argv[4],flush=True)
        try:assert kernel.WaitForSingleObject(ctypes.c_void_p(handle),0xFFFFFFFF)==0
        finally:kernel.CloseHandle(ctypes.c_void_p(handle))
    run(out,int(sys.argv[2]),sys.argv[3])
