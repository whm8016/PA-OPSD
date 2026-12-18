"""Read actual tutor lines with the frozen local Skywork process model, offline."""
import sys,time,json,hashlib,os
from pathlib import Path
import torch
import numpy as np
from ...math_tutor_opd import human_step_features as hf
from ..lesson_rank.pack import extract,NAMES,read,sha,load,write,ROOT
from ..plan_check.freeze import PACK,REV,inputs
BASE=ROOT/'step_guard_20261216_r1'
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,allow_nan=False)
def prepare():
    assert sha(REV/'train.jsonl')=='26d6d42cef4000d3f68a2c682513184d9746c61d5b0b4eba05027eca22bea78f'
    assert sha(REV/'dev.jsonl')=='97dea491a9f267ce633c4bec7e0e3eb1897f3d901b55a124780761350a346068'
    pub,_=inputs()
    train,edited=map(read,[REV/'train.jsonl',REV/'dev.jsonl'])
    assert len(train)==43 and len(edited)==38 and len(pub)==140
    assert len({z['q'] for z in train})==43
    assert not set(z['q'] for z in train)&set(extract(z['public'])[0] for z in pub)
    assert not set(z['id'].split('||')[0] for z in train)&set(z['id'].split('||')[0] for z in pub)
    index={z['id']:z for z in pub}
    for z in edited:
        old=index[z['id']]
        assert z['texts'][0]==old['texts'][0] and old['public']==z['public']
    data=[]
    for key,group in [('train',train),('edit',edited),('dev',pub)]:
        for j,z in enumerate(group):
            raw=z['public'][1]['content']
            q=raw.splitlines()[1][1:-1]
            if key!='dev':assert q==z['q']
            content=raw.split('\n知识点:')[0]
            assert content.startswith('当前题\n['+q+']\n')
            question=content.split('\n',2)[2]
            for i,text in enumerate(z['texts']):
                steps=[s for s in text.splitlines() if s.strip()] or ['']
                data.append(dict(split=key,j=j,id=z['id'],q=q,image='image_' in content,i=i,question=question,
                            steps=steps,digest=hashlib.sha256(text.encode()).hexdigest()))
    assert len(data)==1083
    return data

def reader():
    # Materialize the published model only once. Keep rotary buffers on CPU.
    from accelerate import init_empty_weights
    from unittest.mock import patch
    cls=hf.Qwen2Model
    def init(cfg):
        with init_empty_weights(include_buffers=False):
            return cls(cfg)
    with patch.object(hf,'Qwen2Model',init):
        r=hf.Reader(Path('.codex_tmp/skywork_prm_719b56b'))
    assert not any(t.requires_grad or t.device.type!='cpu' for t in r.reference.parameters())
    assert not any(t.is_meta for t in r.net.buffers())
    return r

@torch.inference_mode()
def run(out,short,threads=10):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    torch.set_num_threads(threads)
    out.mkdir()
    src=prepare()
    code=sha(Path(__file__))
    if short:
        src=[z for z in src if (z['split']=='train' and z['j']<4) or (z['split']=='dev' and z['j']==1 and z['i']<2)]
    else:assert load(BASE/'probe02/done.json')['code']==code
    print('samples',len(src),flush=True)
    write(out/'input.jsonl',src)
    model=reader()
    params=list(model.net.parameters())+[model.w,model.b]
    def fingerprint():
        h=hashlib.sha256()
        for x in params:
            assert x.is_contiguous()
            h.update(memoryview(x.reshape(-1).view(torch.uint8).numpy()))
        return h.hexdigest()
    lock=fingerprint()
    info=dict(sha=hf.WEIGHT,commit=hf.PIN,revision=hf.REV,code=code,reader=sha(Path(hf.__file__)),n=len(src),
              updates=0,external=0,plan=sha(BASE/'预案.md'),threads=threads,dtype=str(params[0].dtype),lock=lock)
    save(out/'config.json',info)
    print('model',info['dtype'],flush=True)
    arr=[];obs=[];checks=[];total=0;started=time.monotonic()
    with (out/'progress.jsonl').open('x',encoding='utf8') as log:
        for i,z in enumerate(src):
            q=z['question'];steps=z['steps']
            ids,_,flags=model.prepare(q,'\n'.join(steps),model.tok,'\n')
            assert len(ids)==len(flags) and sum(flags)==len(steps) and flags[-1]==1
            assert all(ids[j]==model.tok.encode('\n')[-1] for j,x in enumerate(flags) if x)
            hidden,scores,audit=model.steps(q,steps,check=i==0)
            assert torch.isfinite(hidden).all() and torch.isfinite(scores).all()
            if audit:checks.append(audit)
            arr.append(hidden.numpy())
            total+=len(ids)
            obs.append(dict(i=i,logits=scores.tolist(),tokens=ids,indices=[j for j,x in enumerate(flags) if x]))
            if i+1==len(src) or src[i+1]['split']!=z['split']:
                part=out/z['split']
                part.mkdir()
                pick=[j for j in range(i+1) if src[j]['split']==z['split']]
                write(part/'input.jsonl',[src[j] for j in pick])
                write(part/'rows.jsonl',[obs[j] for j in pick])
                np.save(part/'vectors.npy',np.concatenate([arr[j] for j in pick]))
                save(part/'done.json',dict(n=len(pick),cfg=sha(out/'config.json'),hashes={f.name:sha(f) for f in part.iterdir()}))
            dt=time.monotonic()-started
            print(json.dumps(dict(completed=i+1,tokens=total,sec=dt)),file=log,flush=True)
            if i%25==0 or short:print(i+1,total,round(dt,2),flush=True)
    assert lock==fingerprint()
    write(out/'rows.jsonl',obs)
    np.save(out/'vectors.npy',np.concatenate(arr))
    save(out/'done.json',dict(code=code,check=checks,n=len(src),tokens=total,seconds=dt,lock=lock,
                              hashes={f.name:sha(f) for f in out.iterdir() if f.is_file()}))
    print('complete',total,round(dt,2),flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ('short','full')
    run(BASE/sys.argv[2],sys.argv[1]=='short')
