"""Hash bindings and the narrow input boundary shared by local stages."""
from . import DIR, ROOT, DATA, BASE, PARENT, PANEL, START, TOK
from ..study_cards.step_state.io import read, write, lines, rows, sha
from functools import lru_cache
from pathlib import Path
import hashlib,json
def use(stage,key):
    f=ROOT/stage
    s=read(f/'status.json')
    assert s['status']=='done' and s['files'][key]==sha(f/key),str(f/key)
    assert sha(ROOT/'研究约定.md')==read(f/'config.json')['plans']['研究约定.md']
    return f/key
def hashstr(x):return hashlib.sha256(x.encode('utf8')).hexdigest()
def seal(path):
    s=read(path.parent/'status.json')
    assert s['status']=='done' and sha(path)==s['files'][path.name],path
    return path
@lru_cache(None)
def tokenizer():
    from tokenizers import Tokenizer
    assert sha(TOK)=='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539'
    return Tokenizer.from_file(str(TOK))
def encode(t):return tokenizer().encode(t,add_special_tokens=False).ids
def decode(ids):return tokenizer().decode(ids,skip_special_tokens=False)
def prompt(chat):
    assert [x['role'] for x in chat]==['system','user']
    return encode(''.join('<|im_start|>'+r['role']+'\n'+r['content']+'<|im_end|>\n' for r in chat)+'<|im_start|>assistant\n')
def parent_check():
    w=PARENT/'adapter/adapter_model.safetensors'
    assert sha(w)==START==read(PARENT/'generate/config.json')['adapter_sha256']
    h=hashlib.sha256()
    from safetensors import safe_open
    with safe_open(str(w),framework='np') as f:
        keys=sorted(f.keys())
        assert len(keys)==392
        for key in keys:
            arr=f.get_tensor(key)
            assert arr.dtype.name=='float32'
            h.update(key.replace('.weight','.default.weight').encode())
            h.update(arr.tobytes())
    return h.hexdigest()
def audit_gpu(stage):
    main=ROOT/stage
    receipt=read(use(stage,'returned.json'))
    assert receipt['exit']==0 and sha(use(stage,'return.tar'))==receipt['archive']
    for f,d in receipt['files'].items():assert sha(main/f)==d
    spec=read(main/'payload/bind.json')
    for f,d in spec['files'].items():assert sha(main/'payload'/f)==d
    r=main/'result';cfg=read(r/'config.json');done=read(r/'done.json')
    assert cfg['sha']==sha(main/'payload/bind.json') and cfg['snapshot']==spec['snapshot']
    assert spec['api']==cfg['api']==done['api']==0 and read(r/'status.json')['status']=='done'
    assert cfg['parent']['adapter_model.safetensors']==START
    return spec,r,cfg,done
