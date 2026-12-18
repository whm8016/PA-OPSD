"""New natural drafts only. Reuse frozen vectors only after exact question and line checks."""
import hashlib,sys,time,os
from pathlib import Path
import numpy as np
import torch
from ..study_cards.step_guard.encode import reader,BASE,hf
from ..tutor_handoff.pack import rows,write,dump,load,digest

def item(r):
    question=r['public'].split('\n知识点:')[0].split('\n',2)[2]
    steps=[s for s in r['text'].splitlines() if s.strip()] or ['']
    return question,tuple(steps)

def cache(cfg):
    src=BASE/'encode01'
    out={}
    assert all(cfg[k]==load(src/'config.json')[k] for k in ('sha','commit','revision','lock','reader'))
    for key in ('train','dev'):
        f=src/key
        info=load(f/'done.json')
        assert all(digest(f/k)==v for k,v in info['hashes'].items())
        vec=np.load(f/'vectors.npy')
        offset=0
        for r,t in zip(rows(f/'input.jsonl'),rows(f/'rows.jsonl'),strict=True):
            n=len(r['steps'])
            assert len(t['logits'])==n
            out[(r['question'],tuple(r['steps']))]=(vec[offset:offset+n],t)
            offset+=n
        assert offset==len(vec)
    return out

@torch.inference_mode()
def run(out,short):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    torch.set_num_threads(8)
    out.mkdir()
    root=out.parent;src=root/'input01'
    assert all(digest(Path(k))==v for k,v in load(src/'lock.json').items())
    data=rows(src/'train.jsonl')+rows(src/'dev.jsonl')
    keys=list(dict.fromkeys(item(r) for r in data))
    if short:keys=keys[:6]+[item(data[231])]
    start=time.monotonic();print('n',len(keys),flush=True)
    model=reader()
    params=list(model.net.parameters())+[model.w,model.b]
    def signature():
        sha=hashlib.sha256()
        for x in params:
            assert x.is_contiguous() and not x.requires_grad and x.device.type=='cpu'
            sha.update(memoryview(x.reshape(-1).view(torch.uint8).numpy()))
        return sha.hexdigest()
    info=dict(sha=hf.WEIGHT,commit=hf.PIN,revision=hf.REV,lock=signature(),reader=digest(Path(hf.__file__)),entry=digest(Path(__file__)),
        n=len(keys),input=digest(src/'lock.json'),updates=0,api=0,threads=8)
    dump(out/'config.json',info)
    saved=cache(info)
    if not short:
        prev=load(root/'probe01/done.json')
        assert all(v==info[k] for k,v in load(root/'probe01/config.json').items() if k!='n')
        assert all(digest(root/'probe01'/k)==v for k,v in prev['hashes'].items())
    features=[];logs=[];checks=[];total=0
    for j,key in enumerate(keys):
        q,steps=key
        ids,_,flags=model.prepare(q,'\n'.join(steps),model.tok,'\n')
        indices=[m for m,x in enumerate(flags) if x]
        assert len(indices)==len(steps) and indices[-1]==len(ids)-1
        if key in saved and not short:
            h,t=saved[key];scores=t['logits']
            assert t['tokens']==ids and t['indices']==indices
        else:
            x,y,ack=model.steps(q,list(steps),check=j==0)
            h=x.numpy();scores=y.tolist()
            if ack:checks.append(ack)
            if key in saved:assert np.allclose(h,saved[key][0],atol=.001)
            total+=1
        assert np.isfinite(h).all() and np.isfinite(scores).all() and len(scores)==len(h)==len(steps)
        features.append(h)
        logs.append(dict(j=j,question=q,steps=steps,ids=ids,indices=indices,scores=scores,cached=key in saved and not short))
        if j%30==0:print(j,len(keys),total,round(time.monotonic()-start,1),flush=True)
    assert signature()==info['lock']
    write(out/'rows.jsonl',logs)
    np.save(out/'vectors.npy',np.concatenate(features))
    dump(out/'done.json',dict(n=len(keys),forwards=total,seconds=time.monotonic()-start,checks=checks,hashes={f.name:digest(f) for f in out.iterdir()}))
    print('verified',len(keys),total,flush=True)
if __name__=='__main__':
    assert sys.argv[2] in ('small','full')
    run(Path(sys.argv[1]),sys.argv[2]=='small')
