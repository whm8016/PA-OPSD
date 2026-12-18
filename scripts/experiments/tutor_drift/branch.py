"""Replay next-token counterfactuals up to the first divergence, never beyond."""
from pathlib import Path
import sys
import torch
from safetensors.torch import load_file,save_file
from ..tutor_replay.joint_eval import paired,diverge
from ..tutor_handoff.pack import G,load,dump,rows,write,digest
from ..tutor_patch.prepare import H

def candidate(logits,other,idx,vocab,shift,seen=None):
    z=logits+shift
    if seen is not None:
        # CUDA scalar division multiplies by a float32 reciprocal. CPU
        # division rounds differently when repeated logits tie across sets.
        z=torch.where(seen,torch.where(z<0,z*1.05,z*z.new_tensor(1.05).reciprocal()),z)
    x,k=z.max(-1)
    b=vocab[k]
    return torch.where((x>other)|((x==other)&(b<idx)),b,idx)

def fork(base,alt):
    k=diverge(base,alt)
    if k==len(base)==len(alt):return None
    return [k,alt[k] if len(alt)>k else None]

def project(t,w):
    start=(t['lens'].cumsum(0)-t['lens'])[::3]
    assert len(start)==43
    mu=t['h'][start].mean(0)
    b=(mu@w['A'])@w['B']
    z=(t['h']@w['A'])@w['B']
    norm=lambda x:x.double().norm()
    scale=(norm(z-b)/norm(z)).float()
    matched=b*(norm(z)/norm(b.expand_as(z))).float()
    assert abs((norm(matched.expand_as(z))/norm(z)).item()-1)<1e-6
    return b,matched,scale

def analyze(base,actual,j,arm,rec,w,controls,perms):
    b,matched,scale=controls
    vocab=w['vocab'];k=len(base)
    h=rec[arm][j,:k]
    # The actual generate hook runs under BF16 autocast, unlike local fitting.
    shift=h.float()@w['B']
    native=shift.bfloat16().float() if h.dtype==torch.bfloat16 else shift
    x,o,i=(rec[a][j,:k] for a in ('logits','other','idx'))
    seen=rec['seen'][j,:k] if 'seen' in rec else None
    def diff(delta):
        return fork(base,candidate(x,o,i,vocab,delta,seen).tolist())
    assert diff(0.) is None
    acts=fork(base,actual)
    full=fork(base,rec[arm+'_top'][j,:k].tolist())
    diffs=dict(complete=full,native=diff(native),fp32=diff(shift),bias=diff(b),matched=diff(matched),centered=diff(shift-b),scaled=diff(shift*scale))
    # Random vector permutations evaluated at and before the observed divergence.
    if acts and acts[0]<k:
        end=acts[0]+1
        scores=candidate(x[:end],o[:end],i[:end],vocab,b[perms][:,None,:],None if seen is None else seen[:end])
        assert scores.shape==(len(perms),end)
        hits=int((scores==torch.tensor(base[:end-1]+[acts[1]])).all(1).sum())
    else:hits=None
    return dict(observed=acts,first=diffs,shuffle=hits,permutations=len(perms))

def run(root,name,out):
    torch.set_num_threads(3)
    d=root/name;out.mkdir()
    src=root.parent/'tutor_replay_20261216_r1/formal'
    v=load(d/'verified.json')
    assert v['meta']['sha']==digest(src/'receipt.json') and v['meta']['updates']==0
    assert all(digest(d/k)==h for k,h in v['hashes'].items())
    nr=v['n']
    assert nr in (4,140)
    cases={x['i']:x for x in rows(H/'verify02/cases.jsonl') if x['arm']=='joint42'}
    info=rows(G.parent/'panel01/inputs/dev.jsonl')
    parents=rows(G/'generate/responses.jsonl')
    t=load_file(src/'train.safetensors')
    entries=[];summary={};dist={}
    arms=['live','ce','fixed']
    if 'both.jsonl' in v['hashes']:
        arms.append('both')
        from ..tutor_replay.verify import run as verify
        gen=out/'generated'
        gen.mkdir()
        dump(gen/'config.json',dict(ids=[r['id'] for r in parents[:nr]],indices=list(range(1,nr+1))))
        write(gen/'base.jsonl',parents[:nr])
        for arm in arms:
            f=(d if arm=='both' else src)/(arm+'.jsonl')
            if arm!='both':assert digest(f)==load(src/'receipt.json')['hashes'][f.name]
            write(gen/f.name,rows(f)[:nr])
        dump(gen/'done.json',{f.stem:digest(f) for f in gen.glob('*.jsonl')})
        verify(gen,out/'offline')
    for arm in arms:
        w=load_file(src/f'1216_{arm}.safetensors')
        assert torch.equal(t['vocab'],w['vocab'])
        c=project(t,w)
        n=len(w['vocab']);rng=torch.Generator().manual_seed(1216)
        perms=torch.stack([torch.randperm(n,generator=rng) for _ in range(64)])
        save_file(dict(b=c[0],matched=c[1],scale=c[2],vocab=w['vocab'],perms=perms),out/f'{arm}.safetensors')
        responses=rows((d if arm=='both' else src)/f'{arm}.jsonl')
        for off in range(0,nr,4):
            base=rows(d/f'batch{off:03d}.jsonl')
            assert parents[off:off+4]==base
            rec=load_file(d/f'batch{off:03d}.safetensors')
            for j,x in enumerate(base):
                row=responses[off+j]
                assert x['id']==row['id'] and x['prompt']==row['prompt']
                assert x['tokens']==rec['y'][j,:len(x['tokens'])].tolist()
                k=off+j+1
                q=info[k-1]['public'][1]['content'].splitlines()[1][1:-1]
                entries.append(dict(arm=arm,j=k,q=q,no_image=k in cases,old_error=bool(cases.get(k,{}).get('e',0)),
                    **analyze(x['tokens'],row['tokens'],j,arm,rec,w,c,perms)))
        groups={}
        for g in ['all','no_image','old_error']:
            r=[x for x in entries if x['arm']==arm and (g=='all' or x[g])]
            changed=[x for x in r if x['observed'] is not None]
            kept=[x for x in r if x['observed'] is None]
            table={}
            if changed:
                for m in changed[0]['first']:
                    table[m]=dict(hit=paired([x['q'] for x in changed],[int(x['first'][m]==x['observed']) for x in changed]),
                        moved=sum(x['first'][m] is not None for x in kept))
            groups[g]=dict(n=len(r),diff=len(changed),fixed=len(kept),comp=table,
                           shuffle=sum(x['shuffle'] or 0 for x in changed),pool=len(changed)*64)
        summary[arm]=groups
        print(arm,nr,groups['all']['diff'],{k:c['hit']['positive'] for k,c in groups['all']['comp'].items()})
    write(out/'branches.jsonl',entries)
    dump(out/'results.json',dict(entry=digest(Path(__file__)),source=digest(d/'verified.json'),preregister=digest(root/'首分歧约定.md'),summary=summary))
if __name__=='__main__':
    root=Path(sys.argv[1]);run(root,sys.argv[3],root/sys.argv[2])
