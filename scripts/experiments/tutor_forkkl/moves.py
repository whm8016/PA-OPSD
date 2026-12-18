"""Compute exact LoRA effective movement with small Gram matrices."""
from .plan import *
import numpy as np,math
from safetensors import safe_open
from contextlib import ExitStack
def inner(left,right):
    u,v=left;x,y=right
    return float(np.sum((u.T@x)*(v@y.T)))
def delta(b,a,b0,a0):return np.concatenate([b,-b0],1),np.concatenate([a,a0],0)
def stats(c):
    a,b,d=c
    return dict(generic=math.sqrt(a),skill=math.sqrt(b),cos=d/math.sqrt(a*b),split=(a+b-2*d)/(2*(a+b)))
def run(o):
    o.mkdir()
    assert digest(START)==read(BASE/'fit05_in/manifest.json')['parent']
    report={}
    for phase in ('fit04','fit05'):
        src=BASE/phase/'result';totals=np.zeros(3)
        with ExitStack() as stack:
            fs=[]
            for k in ('parent',*ARMS):
                path=START if k=='parent' else src/k/'adapter_model.safetensors'
                cfg=read(path.parent/'adapter_config.json')
                assert cfg['lora_alpha']==16 and cfg['r']==8 and not cfg.get('use_rslora',False)
                if k!='parent':assert digest(path)==read(src/(k+'_receipt.json'))['sha']
                fs.append(stack.enter_context(safe_open(str(path),framework='np')))
            keys=fs[0].keys();assert len(keys)==392 and all(k.keys()==keys for k in fs)
            for key in keys:
                if '.lora_A.' not in key:continue
                other=key.replace('.lora_A.','.lora_B.')
                (b0,a0),(b1,a1),(b2,a2)=[(u.get_tensor(other).astype('float64'),u.get_tensor(key).astype('float64')) for u in fs]
                g=delta(b1,a1,b0,a0);s=delta(b2,a2,b0,a0)
                vec=4*np.array([inner(g,g),inner(s,s),inner(g,s)])
                totals+=vec;add(o/(phase+'.jsonl'),dict(key=key,**stats(vec)))
        z=stats(totals);report[phase]=z
        print(phase,z)
        for k in ARMS:assert math.isclose(z[k],read(src/(k+'_receipt.json'))['effective'],rel_tol=1e-6)
    write(o/'updates.json',report)
if __name__=='__main__':run(Path(sys.argv[1]))
