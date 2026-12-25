"""Reopen all 392 tensors and compute effective weight changes by QR on CPU, without the training code."""
from . import R,BASE,read,sha,dump,lines
from .plan import verify,SPECS
from safetensors.torch import load_file
from pathlib import Path
from math import sqrt,isclose
import sys,hashlib,torch

SOURCE=R.parent/'matched420_bupt_20261215_r1/sft420/adapter'
MODULES=[f"base_model.model.model.layers.{num}.{block}.{layer}_proj"
         for num in range(28) for block,names in (('self_attn',('q','k','v','o')),('mlp',('gate','up','down'))) for layer in names]

def restore(path,expected):
    cfg=read(path/'adapter_config.json')
    assert cfg['r']==8 and cfg['lora_alpha']==16 and not cfg.get('use_rslora') and not cfg.get('use_dora')
    assert not cfg.get('alpha_pattern') and not cfg.get('rank_pattern')
    file=path/'adapter_model.safetensors'
    assert sha(file)==expected
    mats=load_file(file,device='cpu')
    assert len(mats)==392
    h=hashlib.sha256();count=0;values={}
    for name in MODULES:
        ab=[]
        for letter in 'AB':
            tensor=mats.pop(name+f'.lora_{letter}.weight')
            assert tensor.device.type=='cpu' and tensor.dtype==torch.float32
            assert torch.isfinite(tensor).all()
            h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
            h.update(tensor.contiguous().numpy().tobytes())
            count+=tensor.numel();ab.append(tensor)
        a,b=ab;assert a.size(0)==b.size(1)==8
        values[name]=ab
    assert not mats and count==20185088
    return values,h.hexdigest()

def gap(a,b):
    # s||B A - B0 A0||_F = s||R_left R_right^T||_F, with Q factors orthonormal.
    x=torch.cat((a[1],-b[1]),1).double()
    y=torch.cat((a[0].T,b[0].T),1).double()
    r=torch.linalg.qr(x,mode='r').R
    t=torch.linalg.qr(y,mode='r').R
    return (2*torch.linalg.norm(r @ t.T)).item()

def run(tag,mode='full'):
    torch.set_num_threads(2)
    plan=verify()
    assert mode in ('short','full')
    proof=R/(mode+'_check01')/'verified.json';c=read(proof)
    assert c['mode']==mode and c['plan']==sha(R/'plan.json')
    d=R/tag;d.mkdir()
    mats={};ids={}
    mats['b0'],ids['b0']=restore(SOURCE,BASE)
    values=[];main={};pairs={}
    for name,job in c['runs'].items():
        f=R/job/'verified.json'
        assert sha(f)==c['artifacts'][name]
        t=read(f);assert t['init']==ids['b0']
        if name in ('raw','b0'):continue
        path=f.parent/'result'
        assert t['steps']==(32 if mode=='full' else 1)
        mats[name],ids[name]=restore(path/'adapter',t['adapter'])
        assert ids[name]==t['final']
        m=read(path/'done.json')
        assert m['parent']==BASE and m['initial']['weights_sha256']==ids['b0']
        assert list(m['norms'])==MODULES
        norms=[];errors=[]
        for key in MODULES:
            ref=m['norms'][key]['frobenius']
            qr=gap(mats[name][key],mats['b0'][key])
            assert qr>0 and isclose(qr,ref,rel_tol=1e-7,abs_tol=1e-10)
            errors.append(abs(qr-ref)/qr)
            values.append(dict(arm=name,module=key,saved=ref,local=qr))
            norms.append(qr)
        main[name]=dict(frobenius=sqrt(sum(x*x for x in norms)),minimum=min(norms),
                        maximum=max(norms),modules=len(norms),max_relative_diff=max(errors))
    assert set(mats)==set(SPECS)-{'raw'} and len(set(ids.values()))==7
    for j in ('b2-b1','b4-b3','b3-b1','b4-b2','b6-b5','b5-b2','b6-b4','b6-b2','b6-b3'):
        k1,k2=j.split('-')
        norms=[gap(mats[k1][key],mats[k2][key]) for key in MODULES]
        pairs[j]=dict(frobenius=sqrt(sum(x*x for x in norms)),changed=sum(x>0 for x in norms))
    lines(d/'modules.jsonl',values)
    dump(d/'verified.json',dict(mode=mode,api=0,source=sha(__file__),proof=sha(proof),parent=BASE,
        fingerprint=ids,delta=main,between=pairs,modules=sha(d/'modules.jsonl')))
    print(mode,'reconstructed all hashes',len(ids),'modules',len(values),'maximum discrepancy',max(x['max_relative_diff'] for x in main.values()))
if __name__=='__main__':run(*sys.argv[1:])
