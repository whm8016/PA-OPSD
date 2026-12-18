"""Recompute the saved adapter delta and audit same-input free responses."""
from pathlib import Path
import sys,math
import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer
from ..tutor_repair.task import read,rows,digest,write,add,facts
from ..tutor_handoff.pack import G

def run(out):
    out.mkdir();root=out.parent
    p=root/'update02';s=root/'smoke01/result';c=root/'capture01/result'
    for z in [c,s]:
        receipt=read(z.parent/'returned.json')
        assert receipt['rc']=='0' and receipt['sha']==digest(z.parent/'return.tar')
        assert all(digest(z/k)==v for k,v in read(z/'done.json')['hashes'].items())
        cfg=read(z/'config.json')
        assert cfg['input']==digest(root/('panel01' if z==c else 'update02')/'manifest.json')
        assert cfg['code'][0]==digest(z.parent/'engine.py') and cfg['views']==1 and cfg['dev']==192
    cfg,after=[read(z/'config.json') for z in [c,s]]
    assert all(cfg[k]==after[k] for k in ['base','parent','device','torch','tf','peft','seed','generation_batch','code'])
    u=read(s/'update.json')
    f=G/'adapter/adapter_model.safetensors';g=s/'updated/adapter_model.safetensors'
    assert digest(f)==u['base']==cfg['parent'] and digest(g)==u['sha'] and u['entry']==digest(Path(__file__).with_name('step.py'))
    assert u['actual_steps']==1 and u['snapshot_equal'] and u['after']==read(s/'done.json')['reloaded']
    A,B=load_file(f),load_file(g)
    assert A.keys()==B.keys() and len(A)==392
    squared=0.
    for k in A:
        diff=B[k].astype(float)-A[k]
        val=float(np.square(diff).sum())
        assert val>0
        squared+=val
    norm=math.sqrt(squared)
    assert math.isclose(norm,u['step'],rel_tol=1e-4)
    xs={x['i']:x for x in rows(p/'feedback.jsonl')}
    j=rows(s/'position.jsonl');assert len(j)==3*len(xs)
    for r in j:
        x=xs[r['i']];key=r['role'];src='new' if key=='repair' else key
        a=x['start'] if key=='repair' else x[src+'_start'];b=x['new_start'] if key=='repair' else len(x[src])
        assert x[src][a:b]==r['targets'] and (a,b)==(r['start'],r['stop'])
        assert r['error']<2e-6 and r['shift_delta']==0
        assert all((a<=index<b)==(v>0) for index,v in enumerate(r['grad']))
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    archived={t['id']:t for t in rows(G/'generate/responses.jsonl')}
    changes={};examples=[]
    for key in ['train','dev']:
        a,b=rows(c/f'before_{key}.jsonl'),rows(s/f'after_{key}.jsonl')
        data=rows(p/(key+'.jsonl'));assert len(a)==len(b)==len(data)
        assert data==rows(root/f'panel01/{key}.jsonl')
        records=[]
        for x,r,t in zip(data,a,b,strict=True):
            assert x['id']==r['id']==t['id'] and x['prompt']==r['prompt']==t['prompt']
            assert x['prediction']==r['prediction']==t['prediction']
            assert facts(x)[0]==x['q']
            for row in (r,t):
                assert len(row['tokens'])<=192 and tok.decode(row['tokens'],skip_special_tokens=True)==row['content']
            first=next((n for n,(v,w) in enumerate(zip(r['tokens'],t['tokens'])) if v!=w),min(len(r['tokens']),len(t['tokens'])))
            same=r['tokens']==t['tokens']
            rec=dict(i=x['i'],id=x['id'],q=x['q'],public=x['public'],same=same,first=None if same else first,
                     before=r['content'],after=t['content'],old_same=None,diagnosis=r['prediction'])
            if key=='dev':
                old=archived[x['id']]
                assert old['prompt']==x['prompt']
                rec['old_same']=old['tokens']==r['tokens']
            elif x['i'] in xs:
                z=xs[x['i']]
                rec.update(target=z['corrected'],why=z['why'],old_branch=z['old'][z['start']],new_branch=z['new'][z['start']],
                    actual=t['tokens'][z['start']],matches_old=t['tokens'][:z['start']+1]==z['old'][:z['start']+1])
                examples.append(rec['matches_old'])
            add(out/(key+'.jsonl'),rec);records.append(rec)
        changes[key]=dict(n=len(records),different=sum(not t['same'] for t in records),old_same=sum(bool(t['old_same']) for t in records),
            before_limit=sum(len(t['tokens'])==192 for t in a),after_limit=sum(len(t['tokens'])==192 for t in b))
    diff=np.array(u['after'])-u['before']
    proof=dict(steps=u['actual_steps'],norm=norm,changed=len(A),max_grad_error=max(r['error'] for r in j),
        repair_delta=diff[:2].tolist(),guard_delta=diff[2:].tolist(),same_original_fork=examples,free=changes,
        small_only=True,semantic_calls=0,source=digest(s/'update.json'),entry=digest(Path(__file__)))
    write(out/'verified.json',proof)
    print(proof)
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
