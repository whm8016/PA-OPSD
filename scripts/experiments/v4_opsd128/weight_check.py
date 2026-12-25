"""Check the returned LoRAs using a difference factorization and the local re-pack."""
import math
import sys
from pathlib import Path
import numpy as np
from safetensors import safe_open
from ..sft_foundation23.common import V4 as PARENT, V4_SHA
from .train import sha, read, dump, rows


def distance(a, b, a0, b0):
    # Δ(BA) = ΔB A + B0 ΔA. Use two reduced QR factorizations to avoid
    # the close cancellation in ||BA||² - 2<BA,B0A0> + ||B0A0||².
    x=np.concatenate([b-b0,b0],axis=1)
    y=np.concatenate([a,a-a0],axis=0)
    u=np.linalg.qr(x,mode='r')
    v=np.linalg.qr(y.T,mode='r')
    return float(np.linalg.norm(u@v.T,ord='fro'))*2


def audit(out,repack):
    assert __debug__
    root=out.parent
    check=read(root/repack/'verified.json')
    origin=PARENT/'adapter/adapter_model.safetensors'
    assert sha(origin)==V4_SHA
    jobs={}
    with safe_open(str(origin),framework='np') as base:
        assert len(base.keys())==392
        for arm in 'ABCDE':
            for kind in ['short','full']:
                label=arm+'_'+kind
                key=label+'01_gpu'
                job=root/key
                local=root/repack/label/'payload'
                payload=job/'payload'
                meta=read(job/'verified.json')
                binding=read(payload/'bind.json')
                cfg=read(job/'config.json')
                assert sha(payload/'bind.json')==meta['bind']==cfg['files']['bind.json']
                assert binding['uuid']==cfg['uuid']
                assert read(local/'bind.json')==dict(binding,uuid='local-only')
                assert all(sha(local/k)==sha(payload/k)==cfg['files'][k]==v for k,v in binding['sha'].items())
                result=job/'result'
                weights=result/'adapter/adapter_model.safetensors'
                spec=read(result/'adapter/adapter_config.json')
                assert spec['lora_alpha']==16 and spec['r']==8 and not spec.get('use_rslora')
                assert meta['parent']==V4_SHA and meta['teacher_unchanged'] and meta['reloaded']
                assert sha(weights)==meta['adapter']==check['returned'][key]['adapter']
                norms=read(result/'done.json')['norms']
                assert len(norms)==196
                values={};errors=[];param_delta=0.
                with safe_open(str(weights),framework='np') as cur:
                    assert cur.keys()==base.keys()
                    for prefix,norm in norms.items():
                        a,b,a0,b0=[fp.get_tensor(prefix+'.lora_'+v+'.weight').astype('float64')
                                  for fp in (cur,base) for v in ('A','B')]
                        assert a.shape[0]==b.shape[1]==8 and a.shape==a0.shape and b.shape==b0.shape
                        param_delta+=float(np.square(a-a0).sum()+np.square(b-b0).sum())
                        v=distance(a,b,a0,b0)
                        assert v>0 and math.isclose(v,norm['frobenius'],rel_tol=1e-6,abs_tol=1e-9)
                        errors.append(abs(v-norm['frobenius']))
                        values[prefix]=v
                steps=rows(result/'steps.jsonl')
                assert len(steps)==meta['steps']==(1 if kind=='short' else 32)
                assert all(x['updated'] and x['grad']>0 for x in steps)
                assert all(x['teacher_logits_equal'] is (None if arm=='A' else True) for x in steps)
                if kind=='full':
                    assert meta['step1']==read(root/(arm+'_short01_gpu/verified.json'))['final']
                jobs[label]=dict(steps=len(steps),student=meta['adapter'],bind=meta['bind'],
                        count=len(values),min_block=min(values.values()),error=max(errors),
                        total_norm=math.sqrt(math.fsum(x*x for x in values.values())),
                        parameter_norm=math.sqrt(param_delta),grad_min=meta['grad_min'],
                        student_output_delta_min=meta['delta_min'],eos=meta['eos'],
                        empty=meta['empty'],cut=meta['truncated'],kl=meta['kl_tokens'],ce=meta['ce_tokens'])
                dump(out/(label+'.json'),values)
                print(label,jobs[label]['total_norm'],max(errors),flush=True)
    assert len(set(x['student'] for x in jobs.values()))==10
    dump(out/'verified.json',dict(jobs=jobs,api=0,updates=0,base=V4_SHA,code=sha(Path(__file__)),
                  packages=sha(root/repack/'verified.json')))


if __name__=='__main__':
    audit(Path(sys.argv[1]),sys.argv[2])
