"""Offline validation of a plan as a reward signal. No human revisions during selection."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from ..tutor_vector.encode import prepare,clean,MODEL
from ..lesson_rank.pack import ROOT, FOLDERS, NAMES, read, sha, load, write
from ..plan_bridge import input as pi

BASE=ROOT/'plan_check_20261216_r1'
PACK=ROOT/'lesson_rank_20261216_r1/pack01'
B=ROOT/'plan_bridge_20261216_r1'
PLAN=B/'plan'
REV=ROOT/'tutor_replay_20261216_r1/input01'
MODEL_SHA='354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026'

def save(f,v):
    with f.open('x',encoding='utf8') as h:json.dump(v,h,ensure_ascii=False,indent=2,allow_nan=False)

def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return x/np.maximum(norm,1e-10)

def residual(x,q):
    return unit(x-(x@q)[...,None]*q)

def metrics(x,q,p,wrong):
    x,q,p,wrong=map(unit,(x,q,p,wrong))
    return dict(residual=residual(x,q)@residual(p,q),raw=x@p,query=x@q,
                consensus=(x@x.T-np.eye(len(x))).sum(1)/(len(x)-1),
                wrong=residual(x,q)@residual(wrong,q))

def pick(s,texts,ix):
    return min(ix,key=lambda i:(-float(s[i]),hashlib.sha256(texts[i].encode()).hexdigest()))

def inputs():
    f=PACK/'public.jsonl'
    manifest=load(PACK/'manifest.json')
    assert sha(f)==manifest['dev']=='d446a1f9abf4fd62a00f04c0080fc9836d157b7c5a3df365df8086c544d8d4bb'
    pub=read(f)
    assert len(pub)==len({r['id'] for r in pub})==140 and manifest['names']==NAMES
    cfg=load(PLAN/'config.json')
    assert cfg['maker']==sha(Path(pi.__file__)) and cfg['greedy'] and cfg['updates']==0
    assert cfg['base']=='a09a35458c702b33eeacc393d103063234e8bc28'
    assert sha(PLAN/'responses.jsonl')==load(PLAN/'verified.json')['sha256']=='8395c59a64ffe89f446443cadb618b5fc68d3b683d7e5ce7f0fc8d62fdd67632'
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    def verify(data,reply):
        s=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in data['public'])+'<|im_start|>assistant\n'
        assert data['id']==reply['id'] and tok.encode(s,add_special_tokens=False).ids==reply['prompt']
        assert tok.decode(reply['tokens'],skip_special_tokens=True)==reply['content'] and len(reply['tokens'])<=192
    for i,d in enumerate(FOLDERS):
        g=d/'generate/responses.jsonl'
        assert sha(g)==manifest['sources'][d.name]['dev']==load(d/'verified.json')['sha256']
        for r,z in zip(pub,read(g),strict=True):
            verify(r,z)
            assert r['texts'][i]==z['content']
    qs=pi.unique([dict(id=r['id'],public=r['public'],prediction=None) for r in pub])
    plans={}
    for item,z in zip(qs,read(PLAN/'responses.jsonl'),strict=True):
        verify(item,z)
        plans[z['id']]=clean(z['content'])
    assert len(plans)==92
    return pub,plans

def embed(texts,out):
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4)
    assert not torch.cuda.is_available() and sha(MODEL/'model.safetensors')==MODEL_SHA
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModel.from_pretrained(MODEL,local_files_only=True,use_safetensors=True).cpu().eval().requires_grad_(False)
    sizes=[len(t) for t in tok(texts,truncation=False)['input_ids']]
    assert max(sizes)<=512 and not any(t.requires_grad for t in model.parameters())
    vec=[]
    with torch.inference_mode():
        for i in range(0,len(texts),24):
            batch=tok(texts[i:i+24],padding=True,return_tensors='pt')
            vec.append(model(**batch).last_hidden_state[:,0].numpy())
    x=unit(np.concatenate(vec).astype(float))
    assert np.allclose(np.linalg.norm(x,axis=-1),1)
    save(out/'texts.json',texts)
    save(out/'encoder.json',dict(device='cpu',weights=MODEL_SHA,torch=torch.__version__,max_len=max(sizes),n=len(x),updates=0,
        files={z.name:sha(z) for z in MODEL.iterdir() if z.suffix in ['.json','.txt']}))
    np.save(out/'x.npy',x)
    return dict(zip(texts,x,strict=True))

def lock(out,extra):
    save(out/'lock.json',dict(code=sha(Path(__file__)),plan=sha(BASE/'预案.md'),calls=0,
         files={z.name:sha(z) for z in out.iterdir() if z.is_file()},**extra))

def check(out):
    h=load(out/'lock.json')
    assert h['code']==sha(Path(__file__)) and h['plan']==sha(BASE/'预案.md')
    for f,v in h['files'].items():assert sha(out/f)==v
    return h

def run(out,smoke):
    out.mkdir()
    pub,plans=inputs()
    rows=[prepare(r) for r in (pub[:4] if smoke else pub)]
    lookup=list(plans)
    e=embed(sorted(set(plans.values())|{s for r in rows for s in [r['question'],*r['texts']]}),out)
    res=[]
    for raw,r in zip(pub[:len(rows)],rows,strict=True):
        k=r['qid']
        other=lookup[(lookup.index(k)+1)%len(lookup)]
        vals=metrics(np.stack([e[t] for t in r['texts']]),e[r['question']],e[plans[k]],e[plans[other]])
        select=lambda ix:{a:pick(v,raw['texts'],ix) for a,v in vals.items()}
        res.append(dict(id=r['id'],qid=k,placebo=other,choice=select(range(6)),pair=select([2,3]),
                        values={a:v.tolist() for a,v in vals.items()}))
    write(out/'choices.jsonl',res)
    lock(out,dict(n=len(res),pack=sha(PACK/'manifest.json'),notes=sha(PLAN/'responses.jsonl'),arms=NAMES))
    print(len(res),'rows, all prompts and decodes verified')

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('smoke','full')
    run(BASE/sys.argv[2],sys.argv[1]=='smoke')
