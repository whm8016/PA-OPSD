"""No labels in the replay. Read only actual parent prefixes and archived heads."""
import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer
from safetensors.torch import load_file
from ..tutor_handoff.pack import ROOT, G, rows, write, load, dump, digest, ends, question
from ..tutor_drift.branch import project, candidate

D=ROOT/'tutor_drift_20261216_r2'
A=ROOT/'tutor_replay_20261216_r1'
V=ROOT/'tutor_handoff_20261216_r1'
Z=ROOT/'tutor_patch_20261216_r1'
T=Path('.codex_tmp/directed_evidence_tokenizer_20261211/tokenizer.json')
ARMS=('live','fixed','both','ce')
N=128

def group(tok,ids,text):
    assert tok.decode(ids)==text
    edges=ends(text)
    # Incomplete UTF-8 chunks may decode as a trailing replacement character.
    # The real text includes one terminal partial character on some runs.
    g=[];pos=0
    for k in range(len(ids)):
        s=tok.decode(ids[:k+1])
        if len(s)==0 or len(s)==pos and text.startswith(s):
            if not tok.decode([ids[k]]):
                g.append(-1);continue
        if not text.startswith(s):
            assert s.endswith('\ufffd') and text.startswith(s.rstrip('\ufffd'))
            n=min(len(text),len(s.rstrip('\ufffd'))+1)
        else:n=len(s)
        assert 0<n<=len(text)
        g.append(next(j for j,e in enumerate(edges) if n<=e))
        pos=n
    assert set(g)-{-1}==set(range(len(edges))) and pos==len(text)
    return edges,torch.tensor(g)

def penalty(s,seen):
    return torch.where(seen,torch.where(s<0,s*1.05,s*s.new_tensor(1.05).reciprocal()),s)

def restricted(x,seen,other,col,delta):
    z=penalty(x+delta,seen)
    outside=other.expand(z.shape[:-1])
    u=torch.cat([z,outside.unsqueeze(-1)],-1).double()
    return torch.logsumexp(u,-1)-u.gather(-1,col.expand(u.shape[:-1]).unsqueeze(-1)).squeeze(-1)

def summarize(table,g,n):
    reduce=(g[:,None]==torch.arange(n)).double()
    assert reduce.sum(0).min()>0
    return (table@(reduce/reduce.sum(0))).tolist()

def probe(tok,data,j,r,w,b,gen):
    seq=r['tokens'];k=len(seq)
    edges,g=group(tok,seq,r['content'])
    def take(key):return data[key][j,:k]
    x,mask,other,idx=map(take,('logits','seen','other','idx'))
    v=w['live']['vocab']
    y=take('y')
    assert y.tolist()==seq and torch.equal(candidate(x,other,idx,v,0.,mask),y)
    match=torch.cat([y[:,None]==v,(y==idx)[:,None]],1)
    assert match.sum(1).eq(1).all()
    col=match.long().argmax(1)
    def nll(d):return restricted(x,mask,other,col,d)
    parent=nll(0.)
    scores={'uncertain':parent}
    proxy={};gpu={};mismatch={};perm=[];offsets=[]
    for name in ARMS:
        delta=(take(name).float()@w[name]['B']).bfloat16().float()
        pred=candidate(x,other,idx,v,delta,mask)
        actual=take(name+'_top')
        mismatch[name]=torch.where(pred!=actual)[0].tolist()
        gpu[name]=torch.where(actual!=y)[0].tolist()
        c=nll(b[name]);full=nll(delta)
        scores[name]=full-c
        scores[name+'_all']=full-parent
        scores[name+'_const']=c-parent
        if name=='live':
            offsets=torch.randint(1,k,(N,),generator=gen)
            for batch in offsets.split(8):
                rot=(torch.arange(k)[None,:]-batch[:,None])%k
                perm.append(nll(delta[rot])-c)
            proxy=dict(parent=parent.tolist(),full=full.tolist(),constant=c.tolist(),token_to_sentence=g.tolist())
    return dict(ends=edges,score={name:summarize(u,g,len(edges)) for name,u in scores.items()},
                shifts=offsets.tolist(),null=summarize(torch.cat(perm),g,len(edges)),reconstruction=mismatch,
                changed=gpu,trace=proxy)

def run(out,small):
    torch.set_num_threads(2)
    out.mkdir()
    src=D/'full'
    receipt=load(src/'verified.json')
    assert receipt['meta']['sha']==digest(A/'formal/receipt.json')
    assert receipt['meta']['repetition_penalty']==1.05 and receipt['n']==140
    assert all(digest(src/f)==h for f,h in receipt['hashes'].items())
    formal=load(A/'formal/receipt.json')
    assert formal['steps']==33 and formal['n']==140
    tab=A/'formal/train.safetensors'
    assert digest(tab)==formal['hashes'][tab.name]
    t=load_file(tab);weights={};constants={}
    for name in ARMS:
        f=A/f'formal/1216_{name}.safetensors'
        assert digest(f)==formal['hashes'][f.name]
        w=weights[name]=load_file(f)
        assert torch.equal(w['vocab'],t['vocab']) and len(t['vocab'])==380
        constants[name]=project(t,w)[0]
    dev=rows(G.parent/'panel01/inputs/dev.jsonl')
    prior=rows(G/'generate/responses.jsonl')
    train=rows(A/'input01/train.jsonl')
    assert len(set(x['id'].split('||')[0] for x in train+dev))==183
    assert not {x['q'] for x in train}&{question(x)[0] for x in dev}
    tok=Tokenizer.from_file(str(T))
    gen=torch.Generator().manual_seed(1216)
    records=[]
    for off in range(0,4 if small else 140,4):
        f=src/f'batch{off:03}'
        batch=rows(f.with_suffix('.jsonl'))
        assert batch==prior[off:off+4]
        table=load_file(f.with_suffix('.safetensors'))
        for j,r in enumerate(batch):
            i=off+j
            assert dev[i]['id']==r['id'] and dev[i]['prediction']==r['prediction']
            q,stem=question(dev[i])
            item=probe(tok,table,j,r,weights,constants,gen)
            records.append(dict(i=i+1,q=q,id=r['id'],stem=stem,text=r['content'],tokens=r['tokens'],**item))
        print(off+4,flush=True)
    if not small:assert rows(out.parent/'smoke01/signals.jsonl')==records[:4]
    path=out/'signals.jsonl';write(path,records)
    result=dict(input={str(f):digest(f) for f in [T,src/'verified.json',A/'formal/receipt.json',G.parent/'panel01/inputs/dev.jsonl',G/'generate/responses.jsonl',A/'input01/train.jsonl',Path(__file__),out.parent/'约定.md']},
                pred=digest(path),n=len(records),tokens=sum(len(x['tokens']) for x in records),mismatch={a:sum(len(x['reconstruction'][a]) for x in records) for a in ARMS},seed=1216,shifts=N,updates=0,api=0)
    print(result['tokens'],result['mismatch'])
    dump(out/'lock.json',result)

if __name__=='__main__':
    assert __debug__ and sys.argv[2] in ('small','full')
    run(Path(sys.argv[1]),sys.argv[2]=='small')
