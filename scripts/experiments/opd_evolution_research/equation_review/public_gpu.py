"""Public two-turn readouts. The worker is given no analytic targets or privileged messages."""
from pathlib import Path
import json,sys,traceback,time
import torch
import probe_gpu as fr
import train_policy as tp
from gpu import save,read,load,digest

@torch.no_grad()
def run(net,tok,S,T,out):
    assert len(T)==S['n'] and len({(t['i'],t['role_id']) for t in T})==len(T)
    for t in T:
        assert t['s']=='ext' and not t['private'] and list(t['head'])==['P']
        assert set(t)=={'i','q','u','cluster','s','msg','suffix','review','head','private','role_id'}
        fr.render_check(tok,t)
    cfg=load(out/'config.json')
    del cfg['tokens']
    cfg.update(vocabulary=net.config.vocab_size,eos=151645,decoding='greedy',limit=36,training=False)
    save(out/'config.json',cfg)
    benchmark={};hashes={}
    for arm in ['base',*S['models']]:
        if arm!='base':
            if 'base' not in hashes:raise ValueError('unknown base')
            if len(hashes)==1:net,_=tp.wrap(net,4,1218)
            tp.restore(net,tp.load_file(arm+'.safetensors'))
            assert tp.sha_state(tp.cpu_state(net))==S['models'][arm]
            hashes[arm]=S['models'][arm]
        else:hashes[arm]=S['base']
        net.eval()
        start=time.monotonic();n=0
        ident=tp.teacher_id(net)
        B=S['batch']
        for i in range(0,len(T),B):
            g=T[i:i+B];keys=[(t['i'],t['role_id']) for t in g]
            public=[t['head']['P'] for t in g]
            raw=fr.draft(net,tok,public)
            if arm=='base':
                for k,r in zip(keys,raw):benchmark[k]=r
            shared=[benchmark[k] for k in keys]
            ph=[fr.review(t,d) for t,d in zip(g,shared)]
            oh=[fr.review(t,d) for t,d in zip(g,raw)]
            comm=fr.draft(net,tok,ph)
            auto=comm if ph==oh else fr.draft(net,tok,oh)
            for j,t in enumerate(g):
                tokens=dict(draft=raw[j],shared=comm[j],own=auto[j])
                fr.pg.append(out/'samples.jsonl',dict(arm=arm,i=t['i'],role_id=t['role_id'],q=t['q'],batch=i//B,
                          shared_head=ph[j],own_head=oh[j],tokens=tokens,text={k:fr.decode(tok,v) for k,v in tokens.items()}))
                n+=1
            if i+len(g)==len(T) or i%(B*5)==0:print(arm,n,len(T),round(time.monotonic()-start,1),flush=True)
        assert ident==tp.teacher_id(net) and n==len(T)
        if arm!='base':assert tp.sha_state(tp.cpu_state(net))==hashes[arm]
    save(out/'done.json',dict(n=len(T),hashes=hashes,base=S['base'],steps=0,api=0,peak=torch.cuda.max_memory_allocated()))

if __name__=='__main__':
    out=Path('result');out.mkdir()
    save(out/'status.json',dict(status='running'))
    try:
        model,tok,spec=fr.pg.initialize(out,Path(sys.argv[1]))
        run(model,tok,spec,[json.loads(s) for s in read('tasks.jsonl').splitlines()],out)
        save(out/'status.json',dict(status='done'))
    except BaseException:
        save(out/'status.json',dict(status='failed',error=traceback.format_exc()))
        raise
