"""Independent replay of labels, reductions, adapter changes, and public inference inputs."""
from ..tutor_repair.task import Path,read,rows,write,digest,status,facts
from .smoke import dataset,check_batch
from .objective import suffix
import sys

def verify(o,src):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from ..tutor_twins.materialize import dest
    d=o.parent/src
    o.mkdir()
    meta=read(d/'done.json')
    assert meta['steps']==1 and meta['api']==0 and meta['frozen']
    assert all(digest(d/n)==s for n,s in meta['sha'].items())
    batch=read(d/'batch.json')
    ts=dataset(o.parent,batch['source'])
    fit,hold=check_batch(ts)
    assert batch['hold']==[t['i'] for t in hold] and batch['fit']==[t['i'] for t in fit]
    tok=AutoTokenizer.from_pretrained(dest,local_files_only=True)
    for t in ts:
        assert tok.apply_chat_template(t['public'],tokenize=True,add_generation_prompt=True)==t['prompt']
    logs=rows(d/'tokens.jsonl')
    assert len(logs)==4
    for ix,t in enumerate(fit):
        for j,k in enumerate(['chosen','rejected']):
            u=logs[2*ix+j]
            x,cut,y=suffix(t,k)
            assert u['i']==t['i'] and u['labels']==y and cut==u['cut']
            assert len(x)==len(t['prompt'])+len(t[k])-1
            assert x[cut]==t[k][t['prefix']-1] and y[0]==t[k][t['prefix']]
            assert u['scale']==(-5 if j==0 else 5) and min(u['first'],u['last'])>0
            assert len(u['logp'])==len(y) and abs(sum(u['logp'])/len(y)-rows(d/'forward.jsonl')[ix][k])<1e-5
    step=read(d/'step.json')
    old=o.parent.parent/'tutor_lineage_20261216_r1/weights01/live3/adapter_model.safetensors'
    new=d/'adapter/adapter_model.safetensors'
    assert digest(new)==step['weights'] and digest(old)==read(d/'config.json')['parent']
    orig,updated=load_file(str(old)),load_file(str(new))
    assert len(orig)==392 and orig.keys()==updated.keys()
    diff=torch.cat([(updated[k]-orig[k]).flatten() for k in orig])
    assert step['changed']==int(torch.count_nonzero(diff)) and abs(diff.double().norm().item()-.02)<1e-6
    assert all(r['nonzero']==392 for r in rows(d/'grads.jsonl'))
    checks={}
    for name in ('parent','student'):
        checks[name]=[]
        for r,t in zip(rows(d/(name+'.jsonl')),hold,strict=True):
            assert all(r[z]==t[z] for z in ['id','prompt','prediction','i'])
            assert tok.decode(r['tokens'],skip_special_tokens=True)==r['content']
            assert all(r[k]==v for k,v in status(t,r['content']).items())
            _,good,bad=facts(t)
            checks[name].append(dict(i=r['i'],first=r['first'],observed=r['first'] in good|bad,wrong_before=r['first'] in bad,output=len(r['tokens'])))
    write(o/'passed.json',dict(changed=step['changed'],norm=diff.double().norm().item(),roles=checks,source=digest(d/'done.json'),code=digest(__file__)))
    print(read(o/'passed.json'))
if __name__=='__main__':verify(Path(sys.argv[1]),sys.argv[2])
