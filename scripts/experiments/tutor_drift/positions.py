"""Teacher-forced, digit by digit on the original correct reference. No generated-sequence claims."""
from pathlib import Path
import sys,re
import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from ..tutor_handoff.pack import G,rows,dump,digest,write,load
from ..tutor_repair.task import split,q,REF,status
from .branch import candidate

def run(root,out):
    torch.set_num_threads(3);out.mkdir()
    a=root.parent/'tutor_replay_20261216_r1/formal'
    b=root.parent/'tutor_drift_20261216_r2'
    d=b/'full'
    assert digest(d/'verified.json')==load(b/'check_full03/results.json')['source']
    v=load(d/'verified.json')
    assert all(digest(d/k)==h for k,h in v['hashes'].items())
    u=load_file(a/'train.safetensors')
    mu=u['h'][(u['lens'].cumsum(0)-u['lens'])[::3]].mean(0)
    tok=Tokenizer.from_file('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
    vocab=u['vocab']
    digits=[tok.token_to_id(str(i)) for i in range(10)]
    assert digits==list(range(15,25))
    cols=[vocab.tolist().index(i) for i in digits]
    meta=rows(G.parent/'panel01/inputs/dev.jsonl')
    entries=[];tmp=[]
    for off in range(0,140,4):
        rr=rows(d/f'batch{off:03d}.jsonl')
        table=load_file(d/f'batch{off:03d}.safetensors')
        for j,x in enumerate(rr):
            info=meta[off+j]
            s=status(info,x['content'])
            if not s['hit']:continue
            cur=q(split(info)[0])
            # Match the first bracketed external ID using the actual generated stream.
            ids=x['tokens']
            decoded=''.join(tok.decode([k],skip_special_tokens=False) for k in ids)
            m=next(m for m in REF.finditer(decoded) if m.group(1)!=cur)
            assert m.group(1)==s['first']
            length=0;seq=[]
            for t,k in enumerate(ids):
                text=tok.decode([k],skip_special_tokens=False)
                if m.start(1)<=length<m.end(1):
                    assert k in digits
                    seq.append(t)
                    tmp.append({n:table[n][j,t] for n in table})
                length+=len(text)
            assert tok.decode([ids[i] for i in seq])==s['first']
            entries.append(dict(j=off+j+1,q=cur,reference=s['first'],seq=seq))
    assert len(entries)==112
    t={k:torch.stack([r[k] for r in tmp]) for k in tmp[0]}
    g=torch.tensor([j for j,r in enumerate(entries) for i in r['seq']])
    def top(delta):return candidate(t['logits'],t['other'],t['idx'],vocab,delta,t['seen'])
    assert torch.equal(top(0.),t['y'])
    def correct(y):
        return torch.bincount(g[t['y']!=y],minlength=len(entries))==0
    def summary(y):
        return dict(people=int(correct(y).sum()),positions=int((t['y']==y).sum()),to7=int(((y==22)&(y!=t['y'])).sum()))
    rep={}
    for arm in ['live','fixed','ce','both']:
        w=load_file(a/f'1216_{arm}.safetensors')
        assert torch.equal(w['vocab'],vocab)
        shift=(t[arm].float()@w['B'].bfloat16().float()).bfloat16().float()
        full=top(shift);truth=t[arm+'_top']
        rep[arm]=dict(gpu=summary(truth),cpu=summary(full),miss=int((truth!=full).sum()),sweep={})
        for k,c in enumerate(cols):
            z=shift.clone();z[:,c]=0.
            y=top(z)
            rep[arm]['sweep'][k]=summary(y)
            for e,h in zip(entries,correct(y).tolist()):e[f'{arm}_{k}']=int(h)
        print(arm,rep[arm]['miss'],rep[arm]['gpu'],[x['people'] for x in rep[arm]['sweep'].values()])
    r=root/'credit01';records=[]
    for f in sorted(r.glob('*.safetensors')):
        record=load(f.with_suffix('.json'))
        assert digest(f)==record['weights']
        w=load_file(f)
        assert torch.equal(w['vocab'],vocab)
        b0=(mu@w['A'])@w['B']
        assert abs(b0[cols[7]].item()-record['bias7'])<1e-4
        records.append(dict(path=f.stem,seed=record['seed'],plan=record['plan'],args=b0[cols].tolist(),
            strongest=int(b0[cols].argmax()),**summary(top(b0))))
    assert len(records)==210
    write(out/'cases.jsonl',entries);write(out/'fits.jsonl',records)
    result={}
    for key in sorted(set(x['plan'] for x in records)):
        arr=[x for x in records if x['plan']==key]
        result[key]={k:float(np.mean([x[k] for x in arr])) for k in ['people','positions','to7']}
        result[key]['winner']=[x['strongest'] for x in arr]
        print(key,len(arr),result[key]['people'],result[key]['to7'],result[key]['winner'][:6])
    dump(out/'results.json',dict(n=len(entries),tokens=len(g),entry=digest(Path(__file__)),source=digest(d/'verified.json'),
           plan=digest(root/'同前缀检查.md'),replay=rep,constant=result))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,root/sys.argv[2])
